# Evaluation report - dev split - run `20261201T232214Z-006d0d20-f75e6d62-hyg_noTIN__f-4__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.4065 | 0.3994 | 0.3139 |
| accuracy | 0.5132 | 0.5203 | 0.5161 |
| balanced accuracy | 0.5118 | 0.5205 | 0.5165 |
| precision (up) | 0.5071 | 0.5266 | 0.5276 |
| recall / sensitivity (up) | 0.4185 | 0.4199 | 0.3304 |
| specificity (down) | 0.6051 | 0.6211 | 0.7027 |
| F1 (up) | 0.4585 | 0.4672 | 0.4063 |
| MCC | 0.0240 | 0.0419 | 0.0356 |
| AUC | 0.5197 | 0.5215 | 0.5143 |
| Brier | 0.2495 | 0.2496 | 0.2498 |
| ECE (positive class) | 0.0057 | 0.0080 | 0.0061 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 1828 / 1777 / 2723 / 2540 | 2058 / 1850 / 3033 / 2843 | 1712 / 1533 / 3623 / 3470 |
| Gaussian readout: calls up | 0.6218 | 0.6246 | 0.6050 |
| Gaussian readout: MCC | -0.0051 | 0.0151 | 0.0218 |
| Gaussian readout: AUC | 0.4971 | 0.5174 | 0.5186 |
| Gaussian readout: Brier | 0.2501 | 0.2499 | 0.2498 |
| Gaussian readout: ECE | 0.0102 | 0.0061 | 0.0057 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.90 | 107.45 | 123.46 |
| RMSE ($), raw heads | 88.15 | 107.52 | 123.88 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.66 | 74.30 | 85.68 |
| MAE ($), raw heads | 61.12 | 74.87 | 86.61 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0008 | 0.0004 | 0.0013 |
| skill vs zero, raw heads | -0.0049 | -0.0010 | -0.0056 |
| EV, served | 0.0007 | 0.0003 | 0.0011 |
| EV, raw heads | -0.0046 | -0.0009 | -0.0054 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0283 | 0.0463 | 0.0468 |
| corr, Spearman, raw heads | 0.0104 | 0.0337 | 0.0332 |
| mean predicted ($), served | 0.53 | 0.14 | 0.57 |
| mean predicted ($), raw heads | 3.34 | 4.06 | 5.47 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.6392 | 0.6490 | 0.6189 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.1597 | 0.0355 | 0.1041 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 45.20 | 55.40 | 64.11 |
| CRPSS vs constant variance | 0.0459 | 0.0431 | 0.0382 |
| NLL | 5.7987 | 6.0074 | 6.1610 |
| PIT KS | 0.0747 | 0.0655 | 0.0704 |
| var / err^2 Spearman | 0.3456 | 0.3099 | 0.3165 |
| coverage of the 90% interval | 0.8930 | 0.8940 | 0.8962 |
| width of the 90% interval ($) | 264.63 | 329.94 | 381.90 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0186 | [-0.0131, 0.0535] | NOISE |
| h1 | -0.0065 | [-0.0425, 0.0307] | NOISE |
| h2 | -0.0140 | [-0.0485, 0.0238] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.160 / h1 0.035 / h2 0.104) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7958 | 0.1151 | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7384 | 0.9368 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.5614 | 0.1015 | 0.3090 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5682 | 0.5698 | 0.5695 | 0.3908 |
| expected if the two signs were independent | 0.4763 | 0.4768 | 0.4587 | 0.2927 |

- P(up) unanimity (all three horizons call the same side): 0.7981

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0240 vs 0.0405 (-0.0164): does not beat, noise (boot z -1.19) | 0.0419 vs 0.0507 (-0.0088): does not beat, noise (boot z -0.50) | 0.0356 vs 0.0409 (-0.0053): does not beat, noise (boot z -0.24) |
| logreg_lags | direction/auc | 0.5197 vs 0.5252 (-0.0055): does not beat, noise (boot z -0.81) | 0.5215 vs 0.5308 (-0.0093): does not beat, noise (boot z -1.02) | 0.5143 vs 0.5261 (-0.0119): does not beat, noise (boot z -1.13) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.10) | 0.2496 vs 0.2493 (-0.0003): does not beat, noise (DM z -0.79) | 0.2498 vs 0.2494 (-0.0004): does not beat, noise (DM z -0.91) |
| logreg_lags | direction/ece_pos | 0.0057 vs 0.0108 (+0.0051): beats, noise (boot z +1.17) | 0.0080 vs 0.0098 (+0.0018): beats, noise (boot z +0.30) | 0.0061 vs 0.0047 (-0.0014): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/acc | 0.5132 vs 0.5201 (-0.0069): does not beat, noise (DM z -0.89) | 0.5203 vs 0.5253 (-0.0050): does not beat, noise (DM z -0.51) | 0.5161 vs 0.5204 (-0.0044): does not beat, noise (DM z -0.35) |
| logreg_lags | direction/bal_acc | 0.5118 vs 0.5202 (-0.0084): does not beat, noise (boot z -1.24) | 0.5205 vs 0.5253 (-0.0048): does not beat, noise (boot z -0.56) | 0.5165 vs 0.5204 (-0.0039): does not beat, noise (boot z -0.37) |
| class_prior | direction/mcc | 0.0240 vs 0.0000 (+0.0240): beats, noise (boot z +1.03) | 0.0419 vs 0.0000 (+0.0419): beats, noise (boot z +1.66) | 0.0356 vs 0.0000 (+0.0356): beats, noise (boot z +1.32) |
| class_prior | direction/auc | 0.5197 vs 0.5000 (+0.0197): beats, noise (boot z +1.38) | 0.5215 vs 0.5000 (+0.0215): beats, noise (boot z +1.37) | 0.5143 vs 0.5000 (+0.0143): beats, noise (boot z +0.88) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.19) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.84) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.33) |
| class_prior | direction/ece_pos | 0.0057 vs 0.0078 (+0.0021): beats, noise (boot z +0.42) | 0.0080 vs 0.0001 (-0.0079): does not beat, noise (boot z -1.14) | 0.0061 vs 0.0019 (-0.0042): does not beat, noise (boot z -0.69) |
| class_prior | direction/acc | 0.5132 vs 0.4926 (+0.0206): beats, noise (DM z +1.03) | 0.5203 vs 0.5009 (+0.0194): beats, noise (DM z +0.84) | 0.5161 vs 0.4987 (+0.0173): beats, noise (DM z +1.05) |
| class_prior | direction/bal_acc | 0.5118 vs 0.5000 (+0.0118): beats, noise (boot z +1.03) | 0.5205 vs 0.5000 (+0.0205): beats, noise (boot z +1.66) | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +1.32) |
| zero_delta | delta/rmse | 87.90 vs 87.94 (+0.03, +0.04%): beats, noise (DM z +0.77) | 107.45 vs 107.47 (+0.02, +0.02%): beats, noise (DM z +1.69) | 123.46 vs 123.54 (+0.08, +0.06%): beats, noise (DM z +1.39) |
| zero_delta | delta/mae | 60.66 vs 60.64 (-0.02, -0.04%): does not beat, noise (DM z -0.78) | 74.30 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.37) | 85.68 vs 85.71 (+0.03, +0.04%): beats, noise (DM z +0.69) |
| mean_delta | delta/rmse | 87.90 vs 87.95 (+0.05, +0.05%): beats, noise (DM z +0.89) | 107.45 vs 107.49 (+0.04, +0.04%): beats, noise (DM z +1.18) | 123.46 vs 123.58 (+0.12, +0.10%): beats, noise (DM z +1.34) |
| mean_delta | delta/mae | 60.66 vs 60.64 (-0.02, -0.03%): does not beat, noise (DM z -0.54) | 74.30 vs 74.31 (+0.01, +0.01%): beats, noise (DM z +0.18) | 85.68 vs 85.74 (+0.05, +0.06%): beats, noise (DM z +0.75) |
| const_var | variance/crps | 45.20 vs 47.37 (+2.17, +4.59%): beats (DM z +13.28) | 55.40 vs 57.89 (+2.49, +4.31%): beats (DM z +10.80) | 64.11 vs 66.66 (+2.55, +3.82%): beats (DM z +9.22) |
| const_var | variance/nll | 5.7987 vs 5.9261 (+0.1274): beats (DM z +11.29) | 6.0074 vs 6.1233 (+0.1159): beats (DM z +7.96) | 6.1610 vs 6.2611 (+0.1001): beats (DM z +7.11) |
| const_var | variance/pit_ks | 0.0747 vs 0.1063 (+0.0315): beats (boot z +5.86) | 0.0655 vs 0.1055 (+0.0401): beats (boot z +8.45) | 0.0704 vs 0.1009 (+0.0305): beats (boot z +6.35) |
| const_var | variance/corr_var_err2_spearman | 0.3456 vs 0.0000 (+0.3456): beats (boot z +13.37) | 0.3099 vs 0.0000 (+0.3099): beats (boot z +10.94) | 0.3165 vs 0.0000 (+0.3165): beats (boot z +10.30) |

## Backtest (costs included)

- n_trades: 394
- total_return: 0.0523
- sharpe_net: 8.6070
- sharpe_gross: 8.6070
- sortino: 11.8206
- max_drawdown: 0.0381
- hit_rate: 0.6066
- hit_rate_gross: 0.6066
- profit_factor: 1.2139
- avg_hold_bars: 10.1193
- exposure: 0.2685
- turnover: 811.7707
- fees_paid: 0.0000
- traded_notional: 8117763.1259
- breakeven_cost_bps: 1.2894
- gross_edge_per_trade_bps: 1.3098
- costs_paid: 0.0000
- gross_pnl: 523.3702
- net_pnl: 523.3702

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 832.2971, indicator 1441.8334 (clip 20).
Clipped steps over the run: main 29.0000, indicator 48.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.4104 / 20.5762 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.9859 / 46.0671 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.2150 / 21.9943 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.8691 / 82.8508 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.9198 / 39.2067 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 27.7808 / 210.8775 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 389.8499 / 1441.8334 | 5.0000 / 6.0000 | 11.6% / 14.0% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 37.1209 / 589.4957 | 10.0000 / 15.0000 | 23.3% / 34.9% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 832.2971 / 1038.3295 | 11.0000 / 17.0000 | 25.6% / 39.5% | 0.0000 | 2967.0000 / 3353.0000 / 3591.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.831 (corr skip/tower=-0.079), h1=0.705 (corr skip/tower=-0.159), h2=0.673 (corr skip/tower=-0.163).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.87, long_above 0.5183, short_below 0.4776, median 0.4955. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.23% | +8.61 | +3.81% | 394 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.08% .. +4.63%) | -0.17% | -0.31 | | |

The random null enters at the strategy's rate (0.0363 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 97% of its seeds on net return, 92% on net Sharpe and 97% on gross return.
