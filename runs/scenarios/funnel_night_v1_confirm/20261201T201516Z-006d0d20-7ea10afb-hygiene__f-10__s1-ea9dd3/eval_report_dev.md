# Evaluation report - dev split - run `20261201T201516Z-006d0d20-7ea10afb-hygiene__f-10__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.7247 | 0.6918 | 0.7236 |
| accuracy | 0.5154 | 0.5370 | 0.5563 |
| balanced accuracy | 0.5185 | 0.5397 | 0.5577 |
| precision (up) | 0.5059 | 0.5216 | 0.5366 |
| recall / sensitivity (up) | 0.7434 | 0.7321 | 0.7817 |
| specificity (down) | 0.2936 | 0.3473 | 0.3338 |
| F1 (up) | 0.6021 | 0.6091 | 0.6364 |
| MCC | 0.0414 | 0.0860 | 0.1291 |
| AUC | 0.5192 | 0.5424 | 0.5592 |
| Brier | 0.2500 | 0.2493 | 0.2487 |
| ECE (positive class) | 0.0135 | 0.0217 | 0.0386 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 3213 / 3138 / 1304 / 1109 | 3509 / 3219 / 1713 / 1284 | 3985 / 3441 / 1724 / 1113 |
| Gaussian readout: calls up | 0.2789 | 0.3340 | 0.3020 |
| Gaussian readout: MCC | 0.0467 | 0.0249 | 0.0567 |
| Gaussian readout: AUC | 0.5527 | 0.5408 | 0.5568 |
| Gaussian readout: Brier | 0.2494 | 0.2492 | 0.2488 |
| Gaussian readout: ECE | 0.0178 | 0.0029 | 0.0127 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.16 | 178.44 | 208.20 |
| RMSE ($), raw heads | 145.87 | 181.18 | 212.26 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.48 | 114.04 | 131.50 |
| MAE ($), raw heads | 93.55 | 116.35 | 136.50 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0014 | 0.0008 | 0.0030 |
| skill vs zero, raw heads | -0.0085 | -0.0301 | -0.0362 |
| EV, served | 0.0010 | 0.0001 | 0.0020 |
| EV, raw heads | -0.0075 | -0.0306 | -0.0335 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0422 | 0.0223 | 0.0481 |
| corr, Spearman, raw heads | 0.0656 | 0.0610 | 0.0789 |
| mean predicted ($), served | -1.06 | -2.41 | -2.96 |
| mean predicted ($), raw heads | -10.32 | -11.18 | -22.04 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.2629 | 0.3293 | 0.2817 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.1024 | 0.2158 | 0.1344 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.68 | 84.86 | 97.90 |
| CRPSS vs constant variance | 0.1237 | 0.1323 | 0.1375 |
| NLL | 6.2158 | 6.3985 | 6.5355 |
| PIT KS | 0.0941 | 0.0744 | 0.0675 |
| var / err^2 Spearman | 0.4575 | 0.4581 | 0.4388 |
| coverage of the 90% interval | 0.9017 | 0.9032 | 0.9009 |
| width of the 90% interval ($) | 422.13 | 519.85 | 592.60 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0016 | [-0.0268, 0.0322] | NOISE |
| h1 | 0.0228 | [-0.0147, 0.0584] | NOISE |
| h2 | 0.0122 | [-0.0321, 0.0559] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.102 / h1 0.216 / h2 0.134) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7007 | 0.8884 | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.7715 | 0.4387 | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.5244 | 0.3486 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4235 | 0.5733 | 0.5440 | 0.2687 |
| expected if the two signs were independent | 0.3753 | 0.4406 | 0.4177 | 0.1861 |

- P(up) unanimity (all three horizons call the same side): 0.6779

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0414 vs 0.0269 (+0.0145): beats, noise (boot z +0.69) | 0.0860 vs 0.0330 (+0.0530): beats (boot z +2.31) | 0.1291 vs 0.0472 (+0.0819): beats (boot z +2.97) |
| logreg_lags | direction/auc | 0.5192 vs 0.5109 (+0.0083): beats, noise (boot z +1.14) | 0.5424 vs 0.5167 (+0.0257): beats (boot z +2.18) | 0.5592 vs 0.5366 (+0.0227): beats, noise (boot z +1.73) |
| logreg_lags | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.32) | 0.2493 vs 0.2499 (+0.0006): beats, noise (DM z +0.97) | 0.2487 vs 0.2496 (+0.0009): beats, noise (DM z +1.26) |
| logreg_lags | direction/ece_pos | 0.0135 vs 0.0054 (-0.0080): does not beat, noise (boot z -1.11) | 0.0217 vs 0.0102 (-0.0115): does not beat, noise (boot z -1.36) | 0.0386 vs 0.0146 (-0.0240): does not beat, noise (boot z -1.94) |
| logreg_lags | direction/acc | 0.5154 vs 0.5149 (+0.0005): beats, noise (DM z +0.03) | 0.5370 vs 0.5177 (+0.0192): beats, noise (DM z +1.06) | 0.5563 vs 0.5226 (+0.0337): beats, noise (DM z +1.63) |
| logreg_lags | direction/bal_acc | 0.5185 vs 0.5111 (+0.0074): beats, noise (boot z +0.81) | 0.5397 vs 0.5139 (+0.0259): beats (boot z +2.52) | 0.5577 vs 0.5211 (+0.0366): beats (boot z +2.97) |
| class_prior | direction/mcc | 0.0414 vs 0.0000 (+0.0414): beats (boot z +2.16) | 0.0860 vs 0.0000 (+0.0860): beats (boot z +3.75) | 0.1291 vs 0.0000 (+0.1291): beats (boot z +5.26) |
| class_prior | direction/auc | 0.5192 vs 0.5000 (+0.0192): beats, noise (boot z +1.60) | 0.5424 vs 0.5000 (+0.0424): beats (boot z +2.80) | 0.5592 vs 0.5000 (+0.0592): beats (boot z +3.49) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.11) | 0.2493 vs 0.2500 (+0.0006): beats, noise (DM z +0.89) | 0.2487 vs 0.2500 (+0.0013): beats, noise (DM z +1.50) |
| class_prior | direction/ece_pos | 0.0135 vs 0.0004 (-0.0131): does not beat, noise (boot z -1.65) | 0.0217 vs 0.0015 (-0.0202): does not beat, significantly worse (boot z -2.56) | 0.0386 vs 0.0002 (-0.0384): does not beat, significantly worse (boot z -3.32) |
| class_prior | direction/acc | 0.5154 vs 0.5068 (+0.0086): beats, noise (DM z +0.40) | 0.5370 vs 0.5071 (+0.0298): beats, noise (DM z +1.21) | 0.5563 vs 0.5033 (+0.0530): beats, noise (DM z +1.86) |
| class_prior | direction/bal_acc | 0.5185 vs 0.5000 (+0.0185): beats (boot z +2.17) | 0.5397 vs 0.5000 (+0.0397): beats (boot z +3.75) | 0.5577 vs 0.5000 (+0.0577): beats (boot z +5.24) |
| zero_delta | delta/rmse | 145.16 vs 145.26 (+0.10, +0.07%): beats, noise (DM z +1.29) | 178.44 vs 178.52 (+0.07, +0.04%): beats, noise (DM z +0.21) | 208.20 vs 208.51 (+0.31, +0.15%): beats, noise (DM z +0.91) |
| zero_delta | delta/mae | 92.48 vs 92.57 (+0.09, +0.10%): beats (DM z +2.08) | 114.04 vs 114.19 (+0.15, +0.13%): beats, noise (DM z +0.89) | 131.50 vs 131.70 (+0.20, +0.15%): beats, noise (DM z +1.19) |
| mean_delta | delta/rmse | 145.16 vs 145.21 (+0.05, +0.03%): beats, noise (DM z +0.50) | 178.44 vs 178.42 (-0.02, -0.01%): does not beat, noise (DM z -0.06) | 208.20 vs 208.37 (+0.16, +0.08%): beats, noise (DM z +0.44) |
| mean_delta | delta/mae | 92.48 vs 92.59 (+0.11, +0.12%): beats (DM z +2.19) | 114.04 vs 114.24 (+0.20, +0.18%): beats, noise (DM z +1.14) | 131.50 vs 131.85 (+0.35, +0.27%): beats, noise (DM z +1.94) |
| const_var | variance/crps | 69.68 vs 79.52 (+9.83, +12.37%): beats (DM z +25.10) | 84.86 vs 97.80 (+12.94, +13.23%): beats (DM z +19.93) | 97.90 vs 113.51 (+15.61, +13.75%): beats (DM z +16.92) |
| const_var | variance/nll | 6.2158 vs 6.4984 (+0.2826): beats (DM z +15.57) | 6.3985 vs 6.7001 (+0.3016): beats (DM z +9.79) | 6.5355 vs 6.8498 (+0.3143): beats (DM z +8.02) |
| const_var | variance/pit_ks | 0.0941 vs 0.1629 (+0.0688): beats (boot z +12.50) | 0.0744 vs 0.1616 (+0.0872): beats (boot z +13.07) | 0.0675 vs 0.1644 (+0.0970): beats (boot z +11.15) |
| const_var | variance/corr_var_err2_spearman | 0.4575 vs 0.0000 (+0.4575): beats (boot z +20.24) | 0.4581 vs 0.0000 (+0.4581): beats (boot z +18.82) | 0.4388 vs 0.0000 (+0.4388): beats (boot z +17.57) |

## Backtest (costs included)

- n_trades: 737
- total_return: 0.0363
- sharpe_net: 4.3200
- sharpe_gross: 4.3200
- sortino: 5.9276
- max_drawdown: 0.0454
- hit_rate: 0.6201
- hit_rate_gross: 0.6201
- profit_factor: 1.0805
- avg_hold_bars: 7.5563
- exposure: 0.3751
- turnover: 1488.5159
- fees_paid: 0.0000
- traded_notional: 14884983.4175
- breakeven_cost_bps: 0.4878
- gross_edge_per_trade_bps: 0.5000
- costs_paid: 0.0000
- gross_pnl: 363.0106
- net_pnl: 363.0106

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 21.5213, indicator 56.0903 (clip 20).
Clipped steps over the run: main 2.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.5136 / 8.0326 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3836.0000 / 4099.0000 / 4181.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7334 / 2.6879 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3869.0000 / 4100.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.8552 / 6.4274 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3849.0000 / 4046.0000 / 4230.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.5745 / 7.6461 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4656.0000 / 4903.0000 / 5075.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.8885 / 18.2334 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3814.0000 / 4087.0000 / 4188.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.4238 / 26.9425 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3795.0000 / 4069.0000 / 4207.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.7029 / 20.6182 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4006.0000 / 4237.0000 / 4328.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.5213 / 56.0903 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3807.0000 / 4033.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.0209 / 40.6753 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3826.0000 / 4071.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.722 (corr skip/tower=0.086), h1=0.514 (corr skip/tower=-0.183), h2=0.646 (corr skip/tower=-0.461).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2931, long_above 0.5231, short_below 0.4880, median 0.5070. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.63% | +4.32 | +4.54% | 737 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.93% .. +5.34%) | +0.46% | +0.68 | | |

The random null enters at the strategy's rate (0.0794 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 77% of its seeds on net return, 71% on net Sharpe and 77% on gross return.
