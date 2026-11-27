# Evaluation report - dev split - run `20261127T215444Z-e3f02624-57911e3b-var_context__f-8__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11552 | 12297 | 12730 |
| n_eff of the scored moves (n scored // bars ahead) | 1155 | 819 | 636 |
| true up-rate | 0.4973 | 0.4911 | 0.4885 |
| calls up (predicted up-rate) | 0.4645 | 0.6101 | 0.5599 |
| accuracy | 0.5428 | 0.5263 | 0.5314 |
| balanced accuracy | 0.5427 | 0.5283 | 0.5328 |
| precision (up) | 0.5432 | 0.5143 | 0.5177 |
| recall / sensitivity (up) | 0.5074 | 0.6388 | 0.5934 |
| specificity (down) | 0.5779 | 0.4177 | 0.4722 |
| F1 (up) | 0.5247 | 0.5698 | 0.5530 |
| MCC | 0.0855 | 0.0580 | 0.0661 |
| AUC | 0.5665 | 0.5481 | 0.5464 |
| Brier | 0.2485 | 0.2488 | 0.2485 |
| ECE (positive class) | 0.0318 | 0.0168 | 0.0160 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0027 | 0.0089 | 0.0115 |
| TP / FP / TN / FN | 2915 / 2451 / 3356 / 2830 | 3858 / 3644 / 2614 / 2181 | 3690 / 3437 / 3075 / 2528 |
| Gaussian readout: calls up | 0.7940 | 0.5241 | 0.5620 |
| Gaussian readout: MCC | 0.0242 | 0.0820 | 0.0848 |
| Gaussian readout: AUC | 0.5283 | 0.5609 | 0.5662 |
| Gaussian readout: Brier | 0.2499 | 0.2489 | 0.2486 |
| Gaussian readout: ECE | 0.0065 | 0.0309 | 0.0291 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 184.62 | 227.27 | 260.76 |
| RMSE ($), raw heads | 184.93 | 229.15 | 265.29 |
| RMSE ($), zero prediction | 184.65 | 227.35 | 261.14 |
| MAE ($), served | 127.39 | 158.12 | 182.57 |
| MAE ($), raw heads | 127.65 | 158.36 | 185.04 |
| MAE ($), zero prediction | 127.43 | 158.51 | 183.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | 0.0008 | 0.0029 |
| skill vs zero, raw heads | -0.0030 | -0.0159 | -0.0320 |
| EV, served | 0.0003 | 0.0006 | 0.0025 |
| EV, raw heads | -0.0011 | -0.0164 | -0.0307 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0442 | 0.0251 | 0.0539 |
| corr, Spearman, raw heads | 0.0663 | 0.0822 | 0.0873 |
| mean predicted ($), served | 0.46 | 0.72 | 2.64 |
| mean predicted ($), raw heads | 12.08 | 3.93 | 18.52 |
| mean realised ($) | 3.45 | 5.16 | 6.84 |
| share predicted up, raw heads | 0.7984 | 0.5237 | 0.5602 |
| share realised up | 0.4965 | 0.4920 | 0.4878 |
| shrink beta (served = beta x raw, fit on cal) | 0.0377 | 0.1823 | 0.1423 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 94.59 | 117.72 | 135.68 |
| CRPSS vs constant variance | 0.0156 | 0.0104 | 0.0084 |
| NLL | 6.6057 | 6.8324 | 6.9944 |
| PIT KS | 0.0423 | 0.0469 | 0.0425 |
| var / err^2 Spearman | 0.2615 | 0.2231 | 0.2013 |
| coverage of the 90% interval | 0.8882 | 0.8894 | 0.8898 |
| width of the 90% interval ($) | 542.94 | 676.52 | 784.78 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0739 | [0.0460, 0.1047] | WORKS |
| h1 | 0.0498 | [0.0209, 0.0815] | WORKS |
| h2 | 0.0206 | [-0.0053, 0.0473] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.038 / h1 0.182 / h2 0.142) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6348 | 0.9334 | 0.5997 |
| abs(d h1) <= abs(d h2) | 0.7960 | 0.7022 | 0.5743 |
| full chain h0 <= h1 <= h2 | 0.5016 | 0.6403 | 0.3095 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5771 | 0.7612 | 0.7483 | 0.3789 |
| expected if the two signs were independent | 0.4765 | 0.5052 | 0.5070 | 0.1879 |

- P(up) unanimity (all three horizons call the same side): 0.5474

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0855 vs 0.0282 (+0.0573): beats (boot z +2.28) | 0.0580 vs 0.0353 (+0.0227): beats, noise (boot z +1.32) | 0.0661 vs 0.0433 (+0.0228): beats, noise (boot z +1.14) |
| logreg_lags | direction/auc | 0.5665 vs 0.5321 (+0.0344): beats (boot z +2.15) | 0.5481 vs 0.5466 (+0.0015): beats, noise (boot z +0.17) | 0.5464 vs 0.5469 (-0.0005): does not beat, noise (boot z -0.05) |
| logreg_lags | direction/brier | 0.2485 vs 0.2514 (+0.0029): beats, noise (DM z +1.74) | 0.2488 vs 0.2513 (+0.0025): beats, noise (DM z +1.51) | 0.2485 vs 0.2520 (+0.0035): beats, noise (DM z +1.76) |
| logreg_lags | direction/ece_pos | 0.0318 vs 0.0370 (+0.0052): beats, noise (boot z +0.40) | 0.0168 vs 0.0428 (+0.0261): beats (boot z +2.68) | 0.0160 vs 0.0529 (+0.0369): beats (boot z +3.50) |
| logreg_lags | direction/acc | 0.5428 vs 0.5127 (+0.0301): beats (DM z +2.47) | 0.5263 vs 0.5131 (+0.0133): beats, noise (DM z +1.64) | 0.5314 vs 0.5145 (+0.0169): beats, noise (DM z +1.55) |
| logreg_lags | direction/bal_acc | 0.5427 vs 0.5135 (+0.0292): beats (boot z +2.37) | 0.5283 vs 0.5164 (+0.0119): beats, noise (boot z +1.46) | 0.5328 vs 0.5195 (+0.0133): beats, noise (boot z +1.42) |
| class_prior | direction/mcc | 0.0855 vs 0.0000 (+0.0855): beats (boot z +4.67) | 0.0580 vs 0.0000 (+0.0580): beats (boot z +2.59) | 0.0661 vs 0.0000 (+0.0661): beats (boot z +3.31) |
| class_prior | direction/auc | 0.5665 vs 0.5000 (+0.0665): beats (boot z +5.76) | 0.5481 vs 0.5000 (+0.0481): beats (boot z +3.25) | 0.5464 vs 0.5000 (+0.0464): beats (boot z +3.56) |
| class_prior | direction/brier | 0.2485 vs 0.2502 (+0.0016): beats (DM z +3.95) | 0.2488 vs 0.2506 (+0.0018): beats (DM z +2.49) | 0.2485 vs 0.2508 (+0.0023): beats (DM z +2.88) |
| class_prior | direction/ece_pos | 0.0318 vs 0.0132 (-0.0186): does not beat, noise (boot z -1.47) | 0.0168 vs 0.0260 (+0.0092): beats, noise (boot z +1.50) | 0.0160 vs 0.0302 (+0.0142): beats, noise (boot z +1.60) |
| class_prior | direction/acc | 0.5428 vs 0.4973 (+0.0455): beats (DM z +2.98) | 0.5263 vs 0.4911 (+0.0352): beats (DM z +2.39) | 0.5314 vs 0.4885 (+0.0430): beats (DM z +2.56) |
| class_prior | direction/bal_acc | 0.5427 vs 0.5000 (+0.0427): beats (boot z +4.67) | 0.5283 vs 0.5000 (+0.0283): beats (boot z +2.59) | 0.5328 vs 0.5000 (+0.0328): beats (boot z +3.31) |
| zero_delta | delta/rmse | 184.62 vs 184.65 (+0.04, +0.02%): beats, noise (DM z +1.91) | 227.27 vs 227.35 (+0.09, +0.04%): beats, noise (DM z +0.30) | 260.76 vs 261.14 (+0.38, +0.15%): beats, noise (DM z +1.09) |
| zero_delta | delta/mae | 127.39 vs 127.43 (+0.04, +0.03%): beats (DM z +2.77) | 158.12 vs 158.51 (+0.39, +0.25%): beats (DM z +2.65) | 182.57 vs 183.19 (+0.62, +0.34%): beats (DM z +2.71) |
| mean_delta | delta/rmse | 184.62 vs 184.63 (+0.01, +0.01%): beats, noise (DM z +0.26) | 227.27 vs 227.30 (+0.04, +0.02%): beats, noise (DM z +0.12) | 260.76 vs 261.06 (+0.31, +0.12%): beats, noise (DM z +0.85) |
| mean_delta | delta/mae | 127.39 vs 127.46 (+0.07, +0.05%): beats (DM z +2.06) | 158.12 vs 158.58 (+0.46, +0.29%): beats (DM z +2.92) | 182.57 vs 183.33 (+0.76, +0.41%): beats (DM z +3.40) |
| const_var | variance/crps | 94.59 vs 96.09 (+1.50, +1.56%): beats (DM z +4.11) | 117.72 vs 118.96 (+1.23, +1.04%): beats (DM z +2.85) | 135.68 vs 136.82 (+1.15, +0.84%): beats (DM z +2.00) |
| const_var | variance/nll | 6.6057 vs 6.7308 (+0.1251): beats (DM z +4.07) | 6.8324 vs 6.9427 (+0.1103): beats (DM z +3.38) | 6.9944 vs 7.0764 (+0.0820): beats (DM z +2.02) |
| const_var | variance/pit_ks | 0.0423 vs 0.0327 (-0.0096): does not beat, noise (boot z -1.33) | 0.0469 vs 0.0368 (-0.0101): does not beat, noise (boot z -0.87) | 0.0425 vs 0.0354 (-0.0071): does not beat, noise (boot z -0.59) |
| const_var | variance/corr_var_err2_spearman | 0.2615 vs 0.0000 (+0.2615): beats (boot z +10.10) | 0.2231 vs 0.0000 (+0.2231): beats (boot z +7.99) | 0.2013 vs 0.0000 (+0.2013): beats (boot z +6.59) |

## Backtest (costs included)

- n_trades: 608
- total_return: 0.0725
- sharpe_net: 6.0853
- sharpe_gross: 6.0853
- sortino: 8.4862
- max_drawdown: 0.0489
- hit_rate: 0.5789
- hit_rate_gross: 0.5789
- profit_factor: 1.1239
- avg_hold_bars: 10.7122
- exposure: 0.4386
- turnover: 1255.5081
- fees_paid: 0.0000
- traded_notional: 12556014.7342
- breakeven_cost_bps: 1.1548
- gross_edge_per_trade_bps: 1.1897
- costs_paid: 0.0000
- gross_pnl: 724.9542
- net_pnl: 724.9542

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 599.6351, indicator 4644.4805 (clip 20).
Clipped steps over the run: main 40.0000, indicator 47.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 42.7971 / 8.7636 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3009.0000 / 3311.0000 / 3542.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.6542 / 6.6682 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2981.0000 / 3327.0000 / 3512.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.9152 / 10.2069 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2943.0000 / 3361.0000 / 3538.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.7611 / 23.0461 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3607.0000 / 4005.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.9596 / 32.4179 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 2977.0000 / 3320.0000 / 3567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 32.8988 / 127.0926 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3039.0000 / 3338.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 599.6351 / 4644.4805 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3077.0000 / 3459.0000 / 3652.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 42.8454 / 119.8513 | 4.0000 / 7.0000 | 9.3% / 16.3% | 0.0000 | 3014.0000 / 3357.0000 / 3581.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 89.4846 / 353.5954 | 7.0000 / 11.0000 | 16.3% / 25.6% | 0.0000 | 2999.0000 / 3317.0000 / 3516.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 80.5590 / 547.2511 | 23.0000 / 14.0000 | 53.5% / 32.6% | 0.0000 | 2999.0000 / 3349.0000 / 3559.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.937 (corr skip/tower=-0.869), h1=0.591 (corr skip/tower=0.056), h2=0.531 (corr skip/tower=-0.666).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-28T02:18:00 .. 2026-03-10T09:48:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.035, long_above 0.5207, short_below 0.4810, median 0.4999. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.25% | +6.09 | +4.89% | 608 |
| buy and hold | +7.70% | +4.57 | +11.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.78% .. +13.32%) | +0.34% | +0.30 | | |

The random null enters at the strategy's rate (0.0729 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 83% of its seeds on net return, 83% on net Sharpe and 83% on gross return.
