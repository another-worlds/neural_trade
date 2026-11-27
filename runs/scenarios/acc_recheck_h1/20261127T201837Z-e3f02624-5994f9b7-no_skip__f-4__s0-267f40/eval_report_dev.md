# Evaluation report - dev split - run `20261127T201837Z-e3f02624-5994f9b7-no_skip__f-4__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9661 | 10585 | 11185 |
| n_eff of the scored moves (n scored // bars ahead) | 966 | 705 | 559 |
| true up-rate | 0.5153 | 0.5130 | 0.5123 |
| calls up (predicted up-rate) | 0.6350 | 0.3036 | 0.3950 |
| accuracy | 0.4948 | 0.5148 | 0.5142 |
| balanced accuracy | 0.4906 | 0.5199 | 0.5168 |
| precision (up) | 0.5079 | 0.5457 | 0.5335 |
| recall / sensitivity (up) | 0.6260 | 0.3230 | 0.4113 |
| specificity (down) | 0.3553 | 0.7168 | 0.6222 |
| F1 (up) | 0.5608 | 0.4058 | 0.4645 |
| MCC | -0.0194 | 0.0433 | 0.0343 |
| AUC | 0.5036 | 0.5307 | 0.5278 |
| Brier | 0.2500 | 0.2497 | 0.2495 |
| ECE (positive class) | 0.0153 | 0.0260 | 0.0194 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0130 | 0.0123 |
| TP / FP / TN / FN | 3116 / 3019 / 1664 / 1862 | 1754 / 1460 / 3695 / 3676 | 2357 / 2061 / 3394 / 3373 |
| Gaussian readout: calls up | 0.6271 | 0.3591 | 0.4771 |
| Gaussian readout: MCC | 0.0066 | 0.0296 | 0.0413 |
| Gaussian readout: AUC | 0.5176 | 0.5289 | 0.5312 |
| Gaussian readout: Brier | 0.2500 | 0.2496 | 0.2496 |
| Gaussian readout: ECE | 0.0153 | 0.0159 | 0.0142 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 99.89 | 121.41 | 139.55 |
| RMSE ($), raw heads | 99.79 | 122.31 | 140.25 |
| RMSE ($), zero prediction | 99.89 | 121.41 | 139.61 |
| MAE ($), served | 69.09 | 84.26 | 97.49 |
| MAE ($), raw heads | 69.10 | 84.86 | 98.22 |
| MAE ($), zero prediction | 69.09 | 84.32 | 97.56 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | 0.0000 | 0.0008 |
| skill vs zero, raw heads | 0.0020 | -0.0148 | -0.0092 |
| EV, served | 0.0000 | 0.0006 | 0.0009 |
| EV, raw heads | 0.0012 | -0.0100 | -0.0081 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0392 | 0.0239 | 0.0366 |
| corr, Spearman, raw heads | 0.0230 | 0.0374 | 0.0464 |
| mean predicted ($), served | 0.00 | -0.84 | -0.22 |
| mean predicted ($), raw heads | 2.69 | -5.26 | -1.71 |
| mean realised ($) | 2.81 | 4.21 | 5.58 |
| share predicted up, raw heads | 0.6297 | 0.3653 | 0.4809 |
| share realised up | 0.5072 | 0.5078 | 0.5115 |
| shrink beta (served = beta x raw, fit on cal) | 0.0003 | 0.1603 | 0.1258 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.90 | 62.92 | 72.49 |
| CRPSS vs constant variance | 0.0172 | 0.0188 | 0.0194 |
| NLL | 5.9832 | 6.1727 | 6.3043 |
| PIT KS | 0.0866 | 0.0887 | 0.0887 |
| var / err^2 Spearman | 0.2795 | 0.2948 | 0.2959 |
| coverage of the 90% interval | 0.9106 | 0.9120 | 0.9135 |
| width of the 90% interval ($) | 312.56 | 390.19 | 453.91 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0278 | [-0.0038, 0.0610] | NOISE |
| h1 | 0.0198 | [-0.0165, 0.0616] | NOISE |
| h2 | 0.0278 | [-0.0110, 0.0696] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.160 / h2 0.126) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8757 | 1.0000 | 0.5939 |
| abs(d h1) <= abs(d h2) | 0.6152 | 0.4254 | 0.5769 |
| full chain h0 <= h1 <= h2 | 0.5027 | 0.4254 | 0.3065 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4878 | 0.9057 | 0.8356 | 0.4233 |
| expected if the two signs were independent | 0.5264 | 0.5525 | 0.5034 | 0.2252 |

- P(up) unanimity (all three horizons call the same side): 0.4897

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0194 vs 0.0700 (-0.0895): does not beat, significantly worse (boot z -2.74) | 0.0433 vs 0.0515 (-0.0082): does not beat, noise (boot z -0.32) | 0.0343 vs 0.0546 (-0.0203): does not beat, noise (boot z -0.70) |
| logreg_lags | direction/auc | 0.5036 vs 0.5389 (-0.0352): does not beat, significantly worse (boot z -1.96) | 0.5307 vs 0.5280 (+0.0027): beats, noise (boot z +0.18) | 0.5278 vs 0.5276 (+0.0002): beats, noise (boot z +0.01) |
| logreg_lags | direction/brier | 0.2500 vs 0.2489 (-0.0011): does not beat, noise (DM z -1.39) | 0.2497 vs 0.2497 (+0.0000): beats, noise (DM z +0.01) | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.19) |
| logreg_lags | direction/ece_pos | 0.0153 vs 0.0138 (-0.0014): does not beat, noise (boot z -0.15) | 0.0260 vs 0.0075 (-0.0185): does not beat, noise (boot z -1.52) | 0.0194 vs 0.0078 (-0.0117): does not beat, noise (boot z -1.12) |
| logreg_lags | direction/acc | 0.4948 vs 0.5375 (-0.0427): does not beat, significantly worse (DM z -2.84) | 0.5148 vs 0.5282 (-0.0134): does not beat, noise (DM z -0.84) | 0.5142 vs 0.5294 (-0.0152): does not beat, noise (DM z -0.98) |
| logreg_lags | direction/bal_acc | 0.4906 vs 0.5342 (-0.0435): does not beat, significantly worse (boot z -2.75) | 0.5199 vs 0.5249 (-0.0050): does not beat, noise (boot z -0.41) | 0.5168 vs 0.5266 (-0.0098): does not beat, noise (boot z -0.70) |
| class_prior | direction/mcc | -0.0194 vs 0.0000 (-0.0194): does not beat, noise (boot z -0.88) | 0.0433 vs 0.0000 (+0.0433): beats, noise (boot z +1.64) | 0.0343 vs 0.0000 (+0.0343): beats, noise (boot z +1.20) |
| class_prior | direction/auc | 0.5036 vs 0.5000 (+0.0036): beats, noise (boot z +0.26) | 0.5307 vs 0.5000 (+0.0307): beats, noise (boot z +1.83) | 0.5278 vs 0.5000 (+0.0278): beats, noise (boot z +1.52) |
| class_prior | direction/brier | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.87) | 0.2497 vs 0.2498 (+0.0001): beats, noise (DM z +0.12) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +0.42) |
| class_prior | direction/ece_pos | 0.0153 vs 0.0072 (-0.0080): does not beat, noise (boot z -1.17) | 0.0260 vs 0.0033 (-0.0227): does not beat, noise (boot z -1.66) | 0.0194 vs 0.0033 (-0.0161): does not beat, noise (boot z -1.38) |
| class_prior | direction/acc | 0.4948 vs 0.5153 (-0.0205): does not beat, noise (DM z -1.44) | 0.5148 vs 0.5130 (+0.0018): beats, noise (DM z +0.07) | 0.5142 vs 0.5123 (+0.0019): beats, noise (DM z +0.08) |
| class_prior | direction/bal_acc | 0.4906 vs 0.5000 (-0.0094): does not beat, noise (boot z -0.88) | 0.5199 vs 0.5000 (+0.0199): beats, noise (boot z +1.64) | 0.5168 vs 0.5000 (+0.0168): beats, noise (boot z +1.20) |
| zero_delta | delta/rmse | 99.89 vs 99.89 (+0.00, +0.00%): beats (DM z +2.49) | 121.41 vs 121.41 (+0.00, +0.00%): beats, noise (DM z +0.02) | 139.55 vs 139.61 (+0.06, +0.04%): beats, noise (DM z +0.89) |
| zero_delta | delta/mae | 69.09 vs 69.09 (+0.00, +0.00%): beats (DM z +2.37) | 84.26 vs 84.32 (+0.06, +0.07%): beats, noise (DM z +1.00) | 97.49 vs 97.56 (+0.07, +0.07%): beats, noise (DM z +1.24) |
| mean_delta | delta/rmse | 99.89 vs 99.88 (-0.01, -0.01%): does not beat, noise (DM z -1.11) | 121.41 vs 121.39 (-0.02, -0.02%): does not beat, noise (DM z -0.22) | 139.55 vs 139.58 (+0.03, +0.02%): beats, noise (DM z +0.34) |
| mean_delta | delta/mae | 69.09 vs 69.09 (-0.00, -0.01%): does not beat, noise (DM z -0.59) | 84.26 vs 84.31 (+0.05, +0.06%): beats, noise (DM z +0.79) | 97.49 vs 97.55 (+0.05, +0.05%): beats, noise (DM z +0.83) |
| const_var | variance/crps | 51.90 vs 52.80 (+0.91, +1.72%): beats (DM z +5.62) | 62.92 vs 64.13 (+1.21, +1.88%): beats (DM z +6.23) | 72.49 vs 73.92 (+1.44, +1.94%): beats (DM z +5.99) |
| const_var | variance/nll | 5.9832 vs 6.0313 (+0.0481): beats (DM z +2.55) | 6.1727 vs 6.2260 (+0.0533): beats (DM z +2.91) | 6.3043 vs 6.3652 (+0.0608): beats (DM z +3.26) |
| const_var | variance/pit_ks | 0.0866 vs 0.0900 (+0.0034): beats, noise (boot z +0.67) | 0.0887 vs 0.0892 (+0.0005): beats, noise (boot z +0.09) | 0.0887 vs 0.0876 (-0.0011): does not beat, noise (boot z -0.19) |
| const_var | variance/corr_var_err2_spearman | 0.2795 vs 0.0000 (+0.2795): beats (boot z +10.79) | 0.2948 vs 0.0000 (+0.2948): beats (boot z +10.87) | 0.2959 vs 0.0000 (+0.2959): beats (boot z +10.53) |

## Backtest (costs included)

- n_trades: 444
- total_return: 0.0174
- sharpe_net: 2.5584
- sharpe_gross: 2.5584
- sortino: 3.5459
- max_drawdown: 0.0263
- hit_rate: 0.5541
- hit_rate_gross: 0.5541
- profit_factor: 1.0611
- avg_hold_bars: 13.1892
- exposure: 0.3943
- turnover: 894.4091
- fees_paid: 0.0000
- traded_notional: 8944479.3357
- breakeven_cost_bps: 0.3891
- gross_edge_per_trade_bps: 0.4052
- costs_paid: 0.0000
- gross_pnl: 174.0113
- net_pnl: 174.0113

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 163.4920, indicator 344.5111 (clip 20).
Clipped steps over the run: main 43.0000, indicator 41.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 35.0083 / 37.5636 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3036.0000 / 3357.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.0971 / 16.5651 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3004.0000 / 3407.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 12.8895 / 60.1836 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3065.0000 / 3395.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.2334 / 26.6950 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3570.0000 / 4067.0000 / 4315.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.9922 / 64.7668 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3059.0000 / 3392.0000 / 3620.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.9847 / 38.7134 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2984.0000 / 3353.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 32.2110 / 56.0013 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3141.0000 / 3535.0000 / 3747.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.0198 / 80.1912 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3042.0000 / 3356.0000 / 3590.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 38.4264 / 68.4279 | 18.0000 / 12.0000 | 41.9% / 27.9% | 0.0000 | 3026.0000 / 3308.0000 / 3559.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 163.4920 / 344.5111 | 20.0000 / 12.0000 | 46.5% / 27.9% | 0.0000 | 2997.0000 / 3336.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-01T20:30:00 .. 2026-07-12T04:00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9931, long_above 0.5203, short_below 0.4587, median 0.4914. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.74% | +2.56 | +2.63% | 444 |
| buy and hold | +7.06% | +6.46 | +4.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.82% .. +4.73%) | -0.36% | -0.47 | | |

The random null enters at the strategy's rate (0.0494 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 78% on net Sharpe and 78% on gross return.
