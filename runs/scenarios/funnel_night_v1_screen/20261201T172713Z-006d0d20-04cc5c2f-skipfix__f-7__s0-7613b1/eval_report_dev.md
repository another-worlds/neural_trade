# Evaluation report - dev split - run `20261201T172713Z-006d0d20-04cc5c2f-skipfix__f-7__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.2486 | 0.3198 | 0.2902 |
| accuracy | 0.5196 | 0.5296 | 0.5266 |
| balanced accuracy | 0.5283 | 0.5371 | 0.5349 |
| precision (up) | 0.5740 | 0.5785 | 0.5799 |
| recall / sensitivity (up) | 0.2759 | 0.3553 | 0.3237 |
| specificity (down) | 0.7806 | 0.7188 | 0.7461 |
| F1 (up) | 0.3727 | 0.4403 | 0.4155 |
| MCC | 0.0654 | 0.0794 | 0.0769 |
| AUC | 0.5347 | 0.5448 | 0.5442 |
| Brier | 0.2501 | 0.2489 | 0.2489 |
| ECE (positive class) | 0.0359 | 0.0307 | 0.0310 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 1420 / 1054 / 3750 / 3726 | 1997 / 1455 / 3719 / 3623 | 1902 / 1378 / 4050 / 3973 |
| Gaussian readout: calls up | 0.5516 | 0.2702 | 0.7804 |
| Gaussian readout: MCC | 0.0059 | 0.0341 | -0.0166 |
| Gaussian readout: AUC | 0.5128 | 0.5201 | 0.4794 |
| Gaussian readout: Brier | 0.2498 | 0.2500 | 0.2500 |
| Gaussian readout: ECE | 0.0157 | 0.0217 | 0.0187 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.96 | 153.35 | 177.10 |
| RMSE ($), raw heads | 125.45 | 154.16 | 179.58 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.90 | 105.69 | 122.05 |
| MAE ($), raw heads | 86.03 | 106.22 | 123.98 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | 0.0000 | -0.0001 |
| skill vs zero, raw heads | -0.0082 | -0.0106 | -0.0284 |
| EV, served | -0.0005 | 0.0001 | -0.0002 |
| EV, raw heads | -0.0086 | -0.0083 | -0.0252 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0163 | 0.0133 | -0.0353 |
| corr, Spearman, raw heads | 0.0047 | 0.0123 | -0.0208 |
| mean predicted ($), served | 0.28 | -0.20 | 0.39 |
| mean predicted ($), raw heads | 1.95 | -4.43 | 16.47 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.5629 | 0.2504 | 0.7849 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.1417 | 0.0447 | 0.0236 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.54 | 78.05 | 90.48 |
| CRPSS vs constant variance | 0.1482 | 0.1460 | 0.1412 |
| NLL | 6.1806 | 6.4068 | 6.5441 |
| PIT KS | 0.0488 | 0.0434 | 0.0554 |
| var / err^2 Spearman | 0.2648 | 0.2678 | 0.2618 |
| coverage of the 90% interval | 0.9047 | 0.9055 | 0.9035 |
| width of the 90% interval ($) | 392.41 | 486.37 | 561.85 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0230 | [-0.0147, 0.0625] | NOISE |
| h1 | 0.0160 | [-0.0197, 0.0557] | NOISE |
| h2 | 0.0191 | [-0.0162, 0.0562] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.142 / h1 0.045 / h2 0.024) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7246 | 0.3047 | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.6976 | 0.4708 | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.4404 | 0.0686 | 0.3075 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5390 | 0.7719 | 0.4237 | 0.2852 |
| expected if the two signs were independent | 0.4664 | 0.5981 | 0.3742 | 0.1845 |

- P(up) unanimity (all three horizons call the same side): 0.8668

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0654 vs 0.0527 (+0.0127): beats, noise (boot z +1.27) | 0.0794 vs 0.0799 (-0.0005): does not beat, noise (boot z -0.04) | 0.0769 vs 0.0776 (-0.0007): does not beat, noise (boot z -0.06) |
| logreg_lags | direction/auc | 0.5347 vs 0.5297 (+0.0049): beats, noise (boot z +1.18) | 0.5448 vs 0.5412 (+0.0035): beats, noise (boot z +0.54) | 0.5442 vs 0.5441 (+0.0001): beats, noise (boot z +0.02) |
| logreg_lags | direction/brier | 0.2501 vs 0.2498 (-0.0003): does not beat, noise (DM z -0.54) | 0.2489 vs 0.2496 (+0.0007): beats, noise (DM z +1.52) | 0.2489 vs 0.2495 (+0.0006): beats, noise (DM z +1.55) |
| logreg_lags | direction/ece_pos | 0.0359 vs 0.0246 (-0.0113): does not beat, significantly worse (boot z -1.96) | 0.0307 vs 0.0294 (-0.0013): does not beat, noise (boot z -0.24) | 0.0310 vs 0.0312 (+0.0002): beats, noise (boot z +0.05) |
| logreg_lags | direction/acc | 0.5196 vs 0.5148 (+0.0048): beats, noise (DM z +1.18) | 0.5296 vs 0.5245 (+0.0051): beats, noise (DM z +0.83) | 0.5266 vs 0.5198 (+0.0068): beats, noise (DM z +1.16) |
| logreg_lags | direction/bal_acc | 0.5283 vs 0.5231 (+0.0052): beats, noise (boot z +1.21) | 0.5371 vs 0.5347 (+0.0023): beats, noise (boot z +0.37) | 0.5349 vs 0.5314 (+0.0035): beats, noise (boot z +0.64) |
| class_prior | direction/mcc | 0.0654 vs 0.0000 (+0.0654): beats (boot z +3.19) | 0.0794 vs 0.0000 (+0.0794): beats (boot z +3.75) | 0.0769 vs 0.0000 (+0.0769): beats (boot z +3.64) |
| class_prior | direction/auc | 0.5347 vs 0.5000 (+0.0347): beats (boot z +2.55) | 0.5448 vs 0.5000 (+0.0448): beats (boot z +3.07) | 0.5442 vs 0.5000 (+0.0442): beats (boot z +3.11) |
| class_prior | direction/brier | 0.2501 vs 0.2502 (+0.0001): beats, noise (DM z +0.06) | 0.2489 vs 0.2503 (+0.0014): beats, noise (DM z +1.66) | 0.2489 vs 0.2503 (+0.0013): beats, noise (DM z +1.85) |
| class_prior | direction/ece_pos | 0.0359 vs 0.0225 (-0.0134): does not beat, significantly worse (boot z -5.97) | 0.0307 vs 0.0268 (-0.0039): does not beat, noise (boot z -0.83) | 0.0310 vs 0.0260 (-0.0049): does not beat, noise (boot z -1.12) |
| class_prior | direction/acc | 0.5196 vs 0.4828 (+0.0368): beats (DM z +3.30) | 0.5296 vs 0.4793 (+0.0502): beats (DM z +3.70) | 0.5266 vs 0.4802 (+0.0464): beats (DM z +3.63) |
| class_prior | direction/bal_acc | 0.5283 vs 0.5000 (+0.0283): beats (boot z +3.19) | 0.5371 vs 0.5000 (+0.0371): beats (boot z +3.73) | 0.5349 vs 0.5000 (+0.0349): beats (boot z +3.62) |
| zero_delta | delta/rmse | 124.96 vs 124.94 (-0.02, -0.02%): does not beat, noise (DM z -0.74) | 153.35 vs 153.35 (+0.00, +0.00%): beats, noise (DM z +0.11) | 177.10 vs 177.09 (-0.01, -0.00%): does not beat, noise (DM z -0.40) |
| zero_delta | delta/mae | 85.90 vs 85.93 (+0.04, +0.04%): beats, noise (DM z +1.46) | 105.69 vs 105.70 (+0.01, +0.01%): beats, noise (DM z +0.56) | 122.05 vs 122.06 (+0.01, +0.01%): beats, noise (DM z +0.74) |
| mean_delta | delta/rmse | 124.96 vs 125.18 (+0.22, +0.17%): beats, noise (DM z +1.55) | 153.35 vs 153.79 (+0.44, +0.29%): beats, noise (DM z +1.85) | 177.10 vs 177.76 (+0.66, +0.37%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 85.90 vs 86.21 (+0.31, +0.36%): beats (DM z +2.70) | 105.69 vs 106.28 (+0.58, +0.55%): beats (DM z +3.04) | 122.05 vs 122.89 (+0.85, +0.69%): beats (DM z +2.78) |
| const_var | variance/crps | 63.54 vs 74.59 (+11.05, +14.82%): beats (DM z +25.08) | 78.05 vs 91.38 (+13.34, +14.60%): beats (DM z +19.81) | 90.48 vs 105.35 (+14.87, +14.12%): beats (DM z +17.72) |
| const_var | variance/nll | 6.1806 vs 6.4531 (+0.2725): beats (DM z +9.09) | 6.4068 vs 6.6533 (+0.2465): beats (DM z +5.31) | 6.5441 vs 6.7937 (+0.2496): beats (DM z +5.78) |
| const_var | variance/pit_ks | 0.0488 vs 0.1888 (+0.1400): beats (boot z +21.24) | 0.0434 vs 0.1882 (+0.1447): beats (boot z +17.79) | 0.0554 vs 0.1886 (+0.1332): beats (boot z +14.72) |
| const_var | variance/corr_var_err2_spearman | 0.2648 vs 0.0000 (+0.2648): beats (boot z +10.34) | 0.2678 vs 0.0000 (+0.2678): beats (boot z +9.60) | 0.2618 vs 0.0000 (+0.2618): beats (boot z +9.13) |

## Backtest (costs included)

- n_trades: 426
- total_return: 0.0714
- sharpe_net: 8.3980
- sharpe_gross: 8.3980
- sortino: 11.6342
- max_drawdown: 0.0425
- hit_rate: 0.6244
- hit_rate_gross: 0.6244
- profit_factor: 1.1933
- avg_hold_bars: 11.2465
- exposure: 0.3226
- turnover: 882.2450
- fees_paid: 0.0000
- traded_notional: 8822675.9956
- breakeven_cost_bps: 1.6176
- gross_edge_per_trade_bps: 1.6456
- costs_paid: 0.0000
- gross_pnl: 713.5971
- net_pnl: 713.5971

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 90.1492, indicator 508.8933 (clip 20).
Clipped steps over the run: main 16.0000, indicator 43.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 38.6878 / 25.1043 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.2836 / 11.6718 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.6582 / 4.8290 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.7820 / 44.1237 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.8973 / 32.2470 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 90.1492 / 221.4485 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 58.9881 / 106.4636 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 57.5012 / 103.8726 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 44.4238 / 436.0164 | 1.0000 / 9.0000 | 2.3% / 20.9% | 0.0000 | 3978.0000 / 4169.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 23.0550 / 60.8333 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3963.0000 / 4165.0000 / 4297.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 32.0657 / 508.8933 | 6.0000 / 13.0000 | 14.0% / 30.2% | 0.0000 | 3990.0000 / 4153.0000 / 4291.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.895 (corr skip/tower=0.197), h1=0.877 (corr skip/tower=0.009), h2=0.891 (corr skip/tower=0.053).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2701, long_above 0.5278, short_below 0.4522, median 0.4875. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.14% | +8.40 | +4.25% | 426 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.07% .. +5.24%) | +0.12% | +0.22 | | |

The random null enters at the strategy's rate (0.0423 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 96% on net Sharpe and 98% on gross return.
