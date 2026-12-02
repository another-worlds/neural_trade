# Evaluation report - dev split - run `20261201T225441Z-006d0d20-466b5f56-hyg_noTIN__f-6__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.3034 | 0.3606 | 0.3262 |
| accuracy | 0.5171 | 0.5196 | 0.5170 |
| balanced accuracy | 0.5142 | 0.5186 | 0.5149 |
| precision (up) | 0.5158 | 0.5225 | 0.5167 |
| recall / sensitivity (up) | 0.3178 | 0.3794 | 0.3413 |
| specificity (down) | 0.7105 | 0.6579 | 0.6885 |
| F1 (up) | 0.3933 | 0.4396 | 0.4110 |
| MCC | 0.0308 | 0.0388 | 0.0317 |
| AUC | 0.5155 | 0.5219 | 0.5175 |
| Brier | 0.2495 | 0.2496 | 0.2497 |
| ECE (positive class) | 0.0037 | 0.0036 | 0.0024 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1385 / 1300 / 3191 / 2973 | 1861 / 1701 / 3271 / 3044 | 1780 / 1665 / 3680 / 3436 |
| Gaussian readout: calls up | 0.7484 | 0.7197 | 0.6877 |
| Gaussian readout: MCC | 0.0413 | 0.0514 | 0.0539 |
| Gaussian readout: AUC | 0.5213 | 0.5263 | 0.5295 |
| Gaussian readout: Brier | 0.2500 | 0.2497 | 0.2495 |
| Gaussian readout: ECE | 0.0159 | 0.0148 | 0.0143 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.69 | 125.64 | 142.59 |
| RMSE ($), raw heads | 107.04 | 130.34 | 151.47 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.77 | 88.42 | 101.61 |
| MAE ($), raw heads | 74.43 | 91.76 | 108.01 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0014 | -0.0024 | -0.0026 |
| skill vs zero, raw heads | -0.0468 | -0.0786 | -0.1315 |
| EV, served | -0.0004 | -0.0007 | -0.0009 |
| EV, raw heads | -0.0312 | -0.0564 | -0.0985 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0078 | 0.0129 | 0.0110 |
| corr, Spearman, raw heads | 0.0307 | 0.0343 | 0.0354 |
| mean predicted ($), served | 1.71 | 2.59 | 2.79 |
| mean predicted ($), raw heads | 10.80 | 15.35 | 21.38 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7545 | 0.7202 | 0.6843 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.1579 | 0.1688 | 0.1307 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.32 | 65.56 | 75.66 |
| CRPSS vs constant variance | 0.1025 | 0.1055 | 0.0958 |
| NLL | 6.0044 | 6.1940 | 6.3399 |
| PIT KS | 0.0812 | 0.0753 | 0.0935 |
| var / err^2 Spearman | 0.2776 | 0.2667 | 0.2874 |
| coverage of the 90% interval | 0.8981 | 0.8995 | 0.9048 |
| width of the 90% interval ($) | 325.25 | 400.92 | 462.37 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0040 | [-0.0484, 0.0542] | NOISE |
| h1 | 0.0062 | [-0.0378, 0.0549] | NOISE |
| h2 | 0.0114 | [-0.0270, 0.0552] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.158 / h1 0.169 / h2 0.131) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8583 | 0.8776 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.8701 | 0.7356 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.7517 | 0.6408 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4491 | 0.5597 | 0.5978 | 0.4105 |
| expected if the two signs were independent | 0.3774 | 0.4252 | 0.4268 | 0.2905 |

- P(up) unanimity (all three horizons call the same side): 0.8543

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0308 vs 0.0439 (-0.0131): does not beat, noise (boot z -0.90) | 0.0388 vs 0.0607 (-0.0219): does not beat, noise (boot z -1.05) | 0.0317 vs 0.0425 (-0.0108): does not beat, noise (boot z -0.49) |
| logreg_lags | direction/auc | 0.5155 vs 0.5174 (-0.0019): does not beat, noise (boot z -0.34) | 0.5219 vs 0.5211 (+0.0009): beats, noise (boot z +0.12) | 0.5175 vs 0.5162 (+0.0013): beats, noise (boot z +0.11) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.42) | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +0.71) | 0.2497 vs 0.2506 (+0.0009): beats, noise (DM z +0.91) |
| logreg_lags | direction/ece_pos | 0.0037 vs 0.0087 (+0.0050): beats, noise (boot z +0.55) | 0.0036 vs 0.0184 (+0.0148): beats, noise (boot z +1.44) | 0.0024 vs 0.0215 (+0.0192): beats, noise (boot z +1.37) |
| logreg_lags | direction/acc | 0.5171 vs 0.5223 (-0.0052): does not beat, noise (DM z -0.80) | 0.5196 vs 0.5269 (-0.0073): does not beat, noise (DM z -0.73) | 0.5170 vs 0.5205 (-0.0035): does not beat, noise (DM z -0.33) |
| logreg_lags | direction/bal_acc | 0.5142 vs 0.5180 (-0.0039): does not beat, noise (boot z -0.61) | 0.5186 vs 0.5250 (-0.0063): does not beat, noise (boot z -0.67) | 0.5149 vs 0.5167 (-0.0019): does not beat, noise (boot z -0.19) |
| class_prior | direction/mcc | 0.0308 vs 0.0000 (+0.0308): beats, noise (boot z +1.32) | 0.0388 vs 0.0000 (+0.0388): beats, noise (boot z +1.43) | 0.0317 vs 0.0000 (+0.0317): beats, noise (boot z +1.10) |
| class_prior | direction/auc | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.09) | 0.5219 vs 0.5000 (+0.0219): beats, noise (boot z +1.28) | 0.5175 vs 0.5000 (+0.0175): beats, noise (boot z +0.94) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.10) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.67) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.51) |
| class_prior | direction/ece_pos | 0.0037 vs 0.0035 (-0.0002): does not beat, noise (boot z -0.05) | 0.0036 vs 0.0002 (-0.0034): does not beat, noise (boot z -0.52) | 0.0024 vs 0.0021 (-0.0003): does not beat, noise (boot z -0.04) |
| class_prior | direction/acc | 0.5171 vs 0.5075 (+0.0096): beats, noise (DM z +0.71) | 0.5196 vs 0.5034 (+0.0162): beats, noise (DM z +0.97) | 0.5170 vs 0.5061 (+0.0109): beats, noise (DM z +0.64) |
| class_prior | direction/bal_acc | 0.5142 vs 0.5000 (+0.0142): beats, noise (boot z +1.33) | 0.5186 vs 0.5000 (+0.0186): beats, noise (boot z +1.44) | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.10) |
| zero_delta | delta/rmse | 104.69 vs 104.62 (-0.08, -0.07%): does not beat, noise (DM z -0.95) | 125.64 vs 125.50 (-0.15, -0.12%): does not beat, noise (DM z -0.96) | 142.59 vs 142.40 (-0.19, -0.13%): does not beat, noise (DM z -0.90) |
| zero_delta | delta/mae | 72.77 vs 72.82 (+0.05, +0.07%): beats, noise (DM z +0.91) | 88.42 vs 88.53 (+0.11, +0.12%): beats, noise (DM z +0.92) | 101.61 vs 101.73 (+0.13, +0.12%): beats, noise (DM z +0.83) |
| mean_delta | delta/rmse | 104.69 vs 104.64 (-0.05, -0.05%): does not beat, noise (DM z -0.74) | 125.64 vs 125.54 (-0.11, -0.08%): does not beat, noise (DM z -0.76) | 142.59 vs 142.47 (-0.12, -0.09%): does not beat, noise (DM z -0.65) |
| mean_delta | delta/mae | 72.77 vs 72.83 (+0.06, +0.08%): beats, noise (DM z +1.15) | 88.42 vs 88.54 (+0.12, +0.14%): beats, noise (DM z +1.15) | 101.61 vs 101.75 (+0.14, +0.14%): beats, noise (DM z +1.03) |
| const_var | variance/crps | 54.32 vs 60.52 (+6.20, +10.25%): beats (DM z +23.88) | 65.56 vs 73.28 (+7.73, +10.55%): beats (DM z +18.89) | 75.66 vs 83.67 (+8.01, +9.58%): beats (DM z +17.86) |
| const_var | variance/nll | 6.0044 vs 6.2182 (+0.2138): beats (DM z +14.10) | 6.1940 vs 6.4110 (+0.2170): beats (DM z +11.56) | 6.3399 vs 6.5428 (+0.2030): beats (DM z +14.59) |
| const_var | variance/pit_ks | 0.0812 vs 0.1580 (+0.0767): beats (boot z +18.04) | 0.0753 vs 0.1594 (+0.0841): beats (boot z +18.22) | 0.0935 vs 0.1590 (+0.0656): beats (boot z +15.71) |
| const_var | variance/corr_var_err2_spearman | 0.2776 vs 0.0000 (+0.2776): beats (boot z +11.45) | 0.2667 vs 0.0000 (+0.2667): beats (boot z +10.03) | 0.2874 vs 0.0000 (+0.2874): beats (boot z +10.15) |

## Backtest (costs included)

- n_trades: 346
- total_return: 0.0199
- sharpe_net: 3.2545
- sharpe_gross: 3.2545
- sortino: 4.6656
- max_drawdown: 0.0216
- hit_rate: 0.5376
- hit_rate_gross: 0.5376
- profit_factor: 1.0845
- avg_hold_bars: 13.5636
- exposure: 0.3160
- turnover: 703.0088
- fees_paid: 0.0000
- traded_notional: 7030396.6244
- breakeven_cost_bps: 0.5674
- gross_edge_per_trade_bps: 0.5897
- costs_paid: 0.0000
- gross_pnl: 199.4477
- net_pnl: 199.4477

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 199.6182, indicator 549.7172 (clip 20).
Clipped steps over the run: main 58.0000, indicator 66.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.1171 / 22.2479 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.3332 / 8.8284 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.7194 / 9.6637 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.3144 / 29.2501 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 22.9191 / 533.6693 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.9362 / 55.5790 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.0505 / 62.6598 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 42.4477 / 549.7172 | 7.0000 / 10.0000 | 16.3% / 23.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 199.6182 / 204.7554 | 10.0000 / 9.0000 | 23.3% / 20.9% | 0.0000 | 3762.0000 / 4066.0000 / 4220.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 73.5961 / 235.8886 | 13.0000 / 11.0000 | 30.2% / 25.6% | 0.0000 | 3752.0000 / 4050.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 152.2003 / 403.0826 | 25.0000 / 25.0000 | 58.1% / 58.1% | 0.0000 | 3766.0000 / 4046.0000 / 4246.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.774 (corr skip/tower=0.333), h1=0.671 (corr skip/tower=0.348), h2=0.497 (corr skip/tower=0.366).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.422, long_above 0.5132, short_below 0.4746, median 0.4905. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.99% | +3.25 | +2.16% | 346 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.26% .. +4.03%) | -0.17% | -0.28 | | |

The random null enters at the strategy's rate (0.0341 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 81% of its seeds on net return, 75% on net Sharpe and 81% on gross return.
