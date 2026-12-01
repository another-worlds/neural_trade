# Evaluation report - dev split - run `20261201T183050Z-006d0d20-d7b8fbeb-hygiene__f-3__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.1627 | 0.1517 | 0.0989 |
| accuracy | 0.4914 | 0.4950 | 0.4911 |
| balanced accuracy | 0.5072 | 0.5147 | 0.5158 |
| precision (up) | 0.5455 | 0.5763 | 0.6101 |
| recall / sensitivity (up) | 0.1696 | 0.1655 | 0.1136 |
| specificity (down) | 0.8448 | 0.8638 | 0.9179 |
| F1 (up) | 0.2587 | 0.2572 | 0.1916 |
| MCC | 0.0195 | 0.0408 | 0.0527 |
| AUC | 0.5000 | 0.5000 | 0.5009 |
| Brier | 0.2546 | 0.2555 | 0.2547 |
| ECE (positive class) | 0.0551 | 0.0601 | 0.0603 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 684 / 570 / 3103 / 3349 | 759 / 558 / 3540 / 3827 | 568 / 363 / 4057 / 4430 |
| Gaussian readout: calls up | 0.5734 | 0.4147 | 0.4600 |
| Gaussian readout: MCC | -0.0403 | -0.0153 | 0.0107 |
| Gaussian readout: AUC | 0.4761 | 0.4841 | 0.5019 |
| Gaussian readout: Brier | 0.2505 | 0.2507 | 0.2502 |
| Gaussian readout: ECE | 0.0261 | 0.0304 | 0.0312 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.80 | 160.53 | 185.79 |
| RMSE ($), raw heads | 133.50 | 161.84 | 187.07 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.58 | 86.22 | 100.15 |
| MAE ($), raw heads | 71.40 | 87.44 | 101.96 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0027 | -0.0027 | -0.0006 |
| skill vs zero, raw heads | -0.0133 | -0.0191 | -0.0144 |
| EV, served | -0.0033 | -0.0021 | -0.0005 |
| EV, raw heads | -0.0153 | -0.0158 | -0.0136 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0853 | -0.0428 | -0.0110 |
| corr, Spearman, raw heads | -0.0430 | -0.0243 | -0.0047 |
| mean predicted ($), served | 0.62 | -0.65 | -0.11 |
| mean predicted ($), raw heads | 2.30 | -2.98 | -0.88 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.6754 | 0.4947 | 0.5154 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.2714 | 0.2169 | 0.1266 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.58 | 65.23 | 76.69 |
| CRPSS vs constant variance | 0.1436 | 0.1452 | 0.1334 |
| NLL | 5.8617 | 6.0541 | 6.2712 |
| PIT KS | 0.0941 | 0.0954 | 0.1185 |
| var / err^2 Spearman | 0.5862 | 0.5801 | 0.5940 |
| coverage of the 90% interval | 0.8948 | 0.9027 | 0.9005 |
| width of the 90% interval ($) | 330.58 | 416.13 | 485.31 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0009 | [-0.0490, 0.0422] | NOISE |
| h1 | -0.0198 | [-0.0703, 0.0266] | NOISE |
| h2 | -0.0058 | [-0.0672, 0.0542] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.271 / h1 0.217 / h2 0.127) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6076 | 0.5295 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6849 | 0.4357 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.3470 | 0.1176 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4889 | 0.5754 | 0.5390 | 0.2953 |
| expected if the two signs were independent | 0.4091 | 0.5033 | 0.4878 | 0.2345 |

- P(up) unanimity (all three horizons call the same side): 0.7956

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0195 vs 0.0415 (-0.0220): does not beat, noise (boot z -1.16) | 0.0408 vs 0.0396 (+0.0013): beats, noise (boot z +0.06) | 0.0527 vs 0.0503 (+0.0025): beats, noise (boot z +0.16) |
| logreg_lags | direction/auc | 0.5000 vs 0.5137 (-0.0137): does not beat, noise (boot z -1.45) | 0.5000 vs 0.5180 (-0.0179): does not beat, noise (boot z -1.19) | 0.5009 vs 0.5112 (-0.0104): does not beat, noise (boot z -0.74) |
| logreg_lags | direction/brier | 0.2546 vs 0.2521 (-0.0024): does not beat, significantly worse (DM z -3.34) | 0.2555 vs 0.2524 (-0.0030): does not beat, significantly worse (DM z -2.98) | 0.2547 vs 0.2532 (-0.0014): does not beat, noise (DM z -1.87) |
| logreg_lags | direction/ece_pos | 0.0551 vs 0.0499 (-0.0052): does not beat, noise (boot z -1.81) | 0.0601 vs 0.0571 (-0.0030): does not beat, noise (boot z -1.08) | 0.0603 vs 0.0621 (+0.0018): beats, noise (boot z +0.90) |
| logreg_lags | direction/acc | 0.4914 vs 0.4922 (-0.0008): does not beat, noise (DM z -0.11) | 0.4950 vs 0.4870 (+0.0081): beats, noise (DM z +1.15) | 0.4911 vs 0.4868 (+0.0042): beats, noise (DM z +0.92) |
| logreg_lags | direction/bal_acc | 0.5072 vs 0.5116 (-0.0044): does not beat, noise (boot z -0.68) | 0.5147 vs 0.5107 (+0.0040): beats, noise (boot z +0.58) | 0.5158 vs 0.5131 (+0.0027): beats, noise (boot z +0.60) |
| class_prior | direction/mcc | 0.0195 vs 0.0000 (+0.0195): beats, noise (boot z +0.94) | 0.0408 vs 0.0000 (+0.0408): beats, noise (boot z +1.79) | 0.0527 vs 0.0000 (+0.0527): beats (boot z +2.04) |
| class_prior | direction/auc | 0.5000 vs 0.5000 (-0.0000): does not beat, noise (boot z -0.00) | 0.5000 vs 0.5000 (+0.0000): beats, noise (boot z +0.00) | 0.5009 vs 0.5000 (+0.0009): beats, noise (boot z +0.04) |
| class_prior | direction/brier | 0.2546 vs 0.2513 (-0.0033): does not beat, significantly worse (DM z -2.51) | 0.2555 vs 0.2515 (-0.0039): does not beat, significantly worse (DM z -2.51) | 0.2547 vs 0.2518 (-0.0029): does not beat, noise (DM z -1.86) |
| class_prior | direction/ece_pos | 0.0551 vs 0.0427 (-0.0124): does not beat, significantly worse (boot z -3.12) | 0.0601 vs 0.0482 (-0.0119): does not beat, significantly worse (boot z -3.42) | 0.0603 vs 0.0523 (-0.0080): does not beat, significantly worse (boot z -2.62) |
| class_prior | direction/acc | 0.4914 vs 0.4766 (+0.0148): beats, noise (DM z +1.66) | 0.4950 vs 0.4719 (+0.0231): beats (DM z +2.55) | 0.4911 vs 0.4693 (+0.0218): beats (DM z +2.61) |
| class_prior | direction/bal_acc | 0.5072 vs 0.5000 (+0.0072): beats, noise (boot z +0.93) | 0.5147 vs 0.5000 (+0.0147): beats, noise (boot z +1.77) | 0.5158 vs 0.5000 (+0.0158): beats (boot z +2.00) |
| zero_delta | delta/rmse | 132.80 vs 132.62 (-0.18, -0.14%): does not beat, significantly worse (DM z -2.41) | 160.53 vs 160.32 (-0.22, -0.14%): does not beat, noise (DM z -1.74) | 185.79 vs 185.74 (-0.05, -0.03%): does not beat, noise (DM z -0.56) |
| zero_delta | delta/mae | 70.58 vs 70.44 (-0.14, -0.20%): does not beat, significantly worse (DM z -3.13) | 86.22 vs 86.07 (-0.15, -0.18%): does not beat, significantly worse (DM z -2.09) | 100.15 vs 100.08 (-0.07, -0.07%): does not beat, noise (DM z -1.08) |
| mean_delta | delta/rmse | 132.80 vs 132.88 (+0.08, +0.06%): beats, noise (DM z +0.86) | 160.53 vs 160.80 (+0.27, +0.17%): beats (DM z +2.07) | 185.79 vs 186.49 (+0.69, +0.37%): beats (DM z +3.29) |
| mean_delta | delta/mae | 70.58 vs 70.68 (+0.10, +0.14%): beats, noise (DM z +1.13) | 86.22 vs 86.42 (+0.20, +0.23%): beats, noise (DM z +1.59) | 100.15 vs 100.60 (+0.45, +0.45%): beats (DM z +2.33) |
| const_var | variance/crps | 53.58 vs 62.57 (+8.99, +14.36%): beats (DM z +30.22) | 65.23 vs 76.32 (+11.08, +14.52%): beats (DM z +24.91) | 76.69 vs 88.50 (+11.80, +13.34%): beats (DM z +22.77) |
| const_var | variance/nll | 5.8617 vs 6.3116 (+0.4499): beats (DM z +17.08) | 6.0541 vs 6.5037 (+0.4496): beats (DM z +16.42) | 6.2712 vs 6.6512 (+0.3800): beats (DM z +15.38) |
| const_var | variance/pit_ks | 0.0941 vs 0.1940 (+0.0999): beats (boot z +15.14) | 0.0954 vs 0.1981 (+0.1027): beats (boot z +15.42) | 0.1185 vs 0.2031 (+0.0846): beats (boot z +15.94) |
| const_var | variance/corr_var_err2_spearman | 0.5862 vs 0.0000 (+0.5862): beats (boot z +24.60) | 0.5801 vs 0.0000 (+0.5801): beats (boot z +23.79) | 0.5940 vs 0.0000 (+0.5940): beats (boot z +25.01) |

## Backtest (costs included)

- n_trades: 670
- total_return: -0.0754
- sharpe_net: -7.7484
- sharpe_gross: -7.7484
- sortino: -10.5372
- max_drawdown: 0.1352
- hit_rate: 0.5806
- hit_rate_gross: 0.5806
- profit_factor: 0.8472
- avg_hold_bars: 10.1985
- exposure: 0.4602
- turnover: 1293.4287
- fees_paid: 0.0000
- traded_notional: 12935909.0992
- breakeven_cost_bps: -1.1662
- gross_edge_per_trade_bps: -1.1465
- costs_paid: 0.0000
- gross_pnl: -754.2966
- net_pnl: -754.2966

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 177.5267, indicator 600.3101 (clip 20).
Clipped steps over the run: main 8.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.0384 / 6.1996 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3799 / 4.3494 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2873 / 18.5533 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.1962 / 7.2368 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.5422 / 152.5899 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.4336 / 50.2834 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 30.7242 / 63.7128 | 5.0000 / 4.0000 | 11.6% / 9.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 177.5267 / 600.3101 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.936 (corr skip/tower=0.393), h1=0.860 (corr skip/tower=0.294), h2=0.921 (corr skip/tower=0.202).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2812, long_above 0.5035, short_below 0.4575, median 0.4864. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.54% | -7.75 | +13.52% | 670 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.06% .. +8.76%) | +0.49% | +0.51 | | |

The random null enters at the strategy's rate (0.0836 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 5% of its seeds on net return, 6% on net Sharpe and 5% on gross return.
