# Evaluation report - dev split - run `20261201T225018Z-006d0d20-563a9614-hyg_noVC__f-6__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2414 | 0.2178 | 0.1966 |
| accuracy | 0.5245 | 0.5264 | 0.5214 |
| balanced accuracy | 0.5206 | 0.5245 | 0.5177 |
| precision (up) | 0.5351 | 0.5528 | 0.5390 |
| recall / sensitivity (up) | 0.2623 | 0.2424 | 0.2145 |
| specificity (down) | 0.7789 | 0.8065 | 0.8210 |
| F1 (up) | 0.3520 | 0.3370 | 0.3069 |
| MCC | 0.0481 | 0.0593 | 0.0446 |
| AUC | 0.5174 | 0.5189 | 0.5150 |
| Brier | 0.2495 | 0.2496 | 0.2498 |
| ECE (positive class) | 0.0137 | 0.0156 | 0.0126 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1143 / 993 / 3498 / 3215 | 1189 / 962 / 4010 / 3716 | 1119 / 957 / 4388 / 4097 |
| Gaussian readout: calls up | 0.5713 | 0.4987 | 0.5305 |
| Gaussian readout: MCC | 0.0171 | 0.0209 | 0.0303 |
| Gaussian readout: AUC | 0.5060 | 0.5116 | 0.5201 |
| Gaussian readout: Brier | 0.2506 | 0.2500 | 0.2499 |
| Gaussian readout: ECE | 0.0129 | 0.0035 | 0.0085 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.79 | 125.54 | 142.49 |
| RMSE ($), raw heads | 105.57 | 126.62 | 145.86 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.96 | 88.49 | 101.75 |
| MAE ($), raw heads | 73.63 | 89.09 | 104.22 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0033 | -0.0007 | -0.0013 |
| skill vs zero, raw heads | -0.0184 | -0.0179 | -0.0492 |
| EV, served | -0.0025 | -0.0006 | -0.0009 |
| EV, raw heads | -0.0162 | -0.0178 | -0.0471 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0098 | 0.0194 | 0.0222 |
| corr, Spearman, raw heads | 0.0134 | 0.0260 | 0.0378 |
| mean predicted ($), served | 1.33 | 0.09 | 0.83 |
| mean predicted ($), raw heads | 2.99 | 0.28 | 3.37 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.5880 | 0.5039 | 0.5350 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.4434 | 0.3288 | 0.2473 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.91 | 66.82 | 76.93 |
| CRPSS vs constant variance | 0.0763 | 0.0882 | 0.0806 |
| NLL | 6.0637 | 6.2231 | 6.3758 |
| PIT KS | 0.1101 | 0.0999 | 0.1059 |
| var / err^2 Spearman | 0.2129 | 0.2347 | 0.2098 |
| coverage of the 90% interval | 0.8967 | 0.9009 | 0.9054 |
| width of the 90% interval ($) | 325.51 | 401.23 | 461.80 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0043 | [-0.0477, 0.0503] | NOISE |
| h1 | -0.0111 | [-0.0655, 0.0414] | NOISE |
| h2 | -0.0179 | [-0.0689, 0.0394] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.443 / h1 0.329 / h2 0.247) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5567 | 0.4338 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.8451 | 0.7424 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4450 | 0.2813 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4740 | 0.5620 | 0.5233 | 0.3673 |
| expected if the two signs were independent | 0.4470 | 0.4975 | 0.4772 | 0.3211 |

- P(up) unanimity (all three horizons call the same side): 0.9495

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0481 vs 0.0439 (+0.0042): beats, noise (boot z +0.59) | 0.0593 vs 0.0607 (-0.0014): does not beat, noise (boot z -0.26) | 0.0446 vs 0.0425 (+0.0021): beats, noise (boot z +0.31) |
| logreg_lags | direction/auc | 0.5174 vs 0.5174 (+0.0001): beats, noise (boot z +0.02) | 0.5189 vs 0.5211 (-0.0022): does not beat, noise (boot z -0.64) | 0.5150 vs 0.5162 (-0.0011): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0001): beats, noise (DM z +0.27) | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.56) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.76) |
| logreg_lags | direction/ece_pos | 0.0137 vs 0.0087 (-0.0050): does not beat, noise (boot z -0.40) | 0.0156 vs 0.0184 (+0.0028): beats, noise (boot z +0.22) | 0.0126 vs 0.0215 (+0.0090): beats, noise (boot z +0.57) |
| logreg_lags | direction/acc | 0.5245 vs 0.5223 (+0.0021): beats, noise (DM z +0.74) | 0.5264 vs 0.5269 (-0.0005): does not beat, noise (DM z -0.21) | 0.5214 vs 0.5205 (+0.0009): beats, noise (DM z +0.36) |
| logreg_lags | direction/bal_acc | 0.5206 vs 0.5180 (+0.0026): beats, noise (boot z +0.85) | 0.5245 vs 0.5250 (-0.0005): does not beat, noise (boot z -0.22) | 0.5177 vs 0.5167 (+0.0010): beats, noise (boot z +0.37) |
| class_prior | direction/mcc | 0.0481 vs 0.0000 (+0.0481): beats, noise (boot z +1.94) | 0.0593 vs 0.0000 (+0.0593): beats (boot z +2.11) | 0.0446 vs 0.0000 (+0.0446): beats, noise (boot z +1.49) |
| class_prior | direction/auc | 0.5174 vs 0.5000 (+0.0174): beats, noise (boot z +1.15) | 0.5189 vs 0.5000 (+0.0189): beats, noise (boot z +1.09) | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +0.79) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.31) | 0.2496 vs 0.2500 (+0.0003): beats, noise (DM z +1.00) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.69) |
| class_prior | direction/ece_pos | 0.0137 vs 0.0035 (-0.0102): does not beat, noise (boot z -1.30) | 0.0156 vs 0.0002 (-0.0154): does not beat, noise (boot z -1.70) | 0.0126 vs 0.0021 (-0.0104): does not beat, noise (boot z -1.30) |
| class_prior | direction/acc | 0.5245 vs 0.5075 (+0.0170): beats, noise (DM z +1.37) | 0.5264 vs 0.5034 (+0.0230): beats, noise (DM z +1.74) | 0.5214 vs 0.5061 (+0.0153): beats, noise (DM z +1.14) |
| class_prior | direction/bal_acc | 0.5206 vs 0.5000 (+0.0206): beats (boot z +1.98) | 0.5245 vs 0.5000 (+0.0245): beats (boot z +2.15) | 0.5177 vs 0.5000 (+0.0177): beats, noise (boot z +1.52) |
| zero_delta | delta/rmse | 104.79 vs 104.62 (-0.17, -0.16%): does not beat, noise (DM z -0.76) | 125.54 vs 125.50 (-0.04, -0.03%): does not beat, noise (DM z -0.15) | 142.49 vs 142.40 (-0.09, -0.07%): does not beat, noise (DM z -0.28) |
| zero_delta | delta/mae | 72.96 vs 72.82 (-0.13, -0.18%): does not beat, noise (DM z -1.06) | 88.49 vs 88.53 (+0.03, +0.04%): beats, noise (DM z +0.25) | 101.75 vs 101.73 (-0.02, -0.02%): does not beat, noise (DM z -0.08) |
| mean_delta | delta/rmse | 104.79 vs 104.64 (-0.15, -0.14%): does not beat, noise (DM z -0.67) | 125.54 vs 125.54 (+0.00, +0.00%): beats, noise (DM z +0.00) | 142.49 vs 142.47 (-0.03, -0.02%): does not beat, noise (DM z -0.09) |
| mean_delta | delta/mae | 72.96 vs 72.83 (-0.13, -0.17%): does not beat, noise (DM z -1.03) | 88.49 vs 88.54 (+0.05, +0.05%): beats, noise (DM z +0.34) | 101.75 vs 101.75 (-0.01, -0.01%): does not beat, noise (DM z -0.03) |
| const_var | variance/crps | 55.91 vs 60.52 (+4.62, +7.63%): beats (DM z +26.42) | 66.82 vs 73.28 (+6.47, +8.82%): beats (DM z +20.26) | 76.93 vs 83.67 (+6.74, +8.06%): beats (DM z +18.35) |
| const_var | variance/nll | 6.0637 vs 6.2182 (+0.1545): beats (DM z +22.19) | 6.2231 vs 6.4110 (+0.1879): beats (DM z +18.28) | 6.3758 vs 6.5428 (+0.1670): beats (DM z +17.89) |
| const_var | variance/pit_ks | 0.1101 vs 0.1580 (+0.0479): beats (boot z +16.73) | 0.0999 vs 0.1594 (+0.0594): beats (boot z +16.80) | 0.1059 vs 0.1590 (+0.0531): beats (boot z +17.28) |
| const_var | variance/corr_var_err2_spearman | 0.2129 vs 0.0000 (+0.2129): beats (boot z +8.00) | 0.2347 vs 0.0000 (+0.2347): beats (boot z +8.18) | 0.2098 vs 0.0000 (+0.2098): beats (boot z +6.51) |

## Backtest (costs included)

- n_trades: 278
- total_return: -0.0045
- sharpe_net: -0.6483
- sharpe_gross: -0.6483
- sortino: -0.9054
- max_drawdown: 0.0417
- hit_rate: 0.5180
- hit_rate_gross: 0.5180
- profit_factor: 0.9788
- avg_hold_bars: 13.9856
- exposure: 0.2619
- turnover: 557.7462
- fees_paid: 0.0000
- traded_notional: 5577645.5619
- breakeven_cost_bps: -0.1628
- gross_edge_per_trade_bps: -0.1406
- costs_paid: 0.0000
- gross_pnl: -45.3927
- net_pnl: -45.3927

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 57.9111, indicator 279.8538 (clip 20).
Clipped steps over the run: main 9.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 57.9111 / 279.8538 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6025 / 9.4700 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.6148 / 11.1062 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.4627 / 54.1984 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.5300 / 29.6425 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.9569 / 57.6463 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 32.9140 / 49.6596 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.9074 / 32.9431 | 6.0000 / 2.0000 | 14.0% / 4.7% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.897 (corr skip/tower=0.691), h1=0.874 (corr skip/tower=0.545), h2=0.809 (corr skip/tower=0.701).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.556, long_above 0.5058, short_below 0.4820, median 0.4904. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.45% | -0.65 | +4.17% | 278 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.92% .. +4.07%) | -0.23% | -0.51 | | |

The random null enters at the strategy's rate (0.0254 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 52% of its seeds on net return, 54% on net Sharpe and 52% on gross return.
