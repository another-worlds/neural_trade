# Evaluation report - dev split - run `20261127T183421Z-1cb46ac2-7bfde628-control__f-8__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11552 | 12297 | 12730 |
| n_eff of the scored moves (n scored // bars ahead) | 1155 | 819 | 636 |
| true up-rate | 0.4973 | 0.4911 | 0.4885 |
| calls up (predicted up-rate) | 0.4325 | 0.6411 | 0.5458 |
| accuracy | 0.5224 | 0.5188 | 0.5218 |
| balanced accuracy | 0.5221 | 0.5213 | 0.5228 |
| precision (up) | 0.5228 | 0.5077 | 0.5094 |
| recall / sensitivity (up) | 0.4547 | 0.6629 | 0.5692 |
| specificity (down) | 0.5895 | 0.3798 | 0.4765 |
| F1 (up) | 0.4864 | 0.5750 | 0.5376 |
| MCC | 0.0445 | 0.0445 | 0.0458 |
| AUC | 0.5267 | 0.5386 | 0.5378 |
| Brier | 0.2500 | 0.2494 | 0.2491 |
| ECE (positive class) | 0.0222 | 0.0167 | 0.0153 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0027 | 0.0089 | 0.0115 |
| TP / FP / TN / FN | 2612 / 2384 / 3423 / 3133 | 4003 / 3881 / 2377 / 2036 | 3539 / 3409 / 3103 / 2679 |
| Gaussian readout: calls up | 0.3232 | 0.5095 | 0.5996 |
| Gaussian readout: MCC | 0.0951 | 0.0932 | 0.0858 |
| Gaussian readout: AUC | 0.5517 | 0.5641 | 0.5621 |
| Gaussian readout: Brier | 0.2493 | 0.2490 | 0.2488 |
| Gaussian readout: ECE | 0.0392 | 0.0381 | 0.0266 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 184.50 | 227.12 | 260.74 |
| RMSE ($), raw heads | 184.44 | 227.40 | 262.27 |
| RMSE ($), zero prediction | 184.65 | 227.35 | 261.14 |
| MAE ($), served | 127.21 | 158.16 | 182.64 |
| MAE ($), raw heads | 126.79 | 157.93 | 183.33 |
| MAE ($), zero prediction | 127.43 | 158.51 | 183.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0016 | 0.0021 | 0.0030 |
| skill vs zero, raw heads | 0.0023 | -0.0004 | -0.0087 |
| EV, served | 0.0017 | 0.0019 | 0.0025 |
| EV, raw heads | 0.0031 | -0.0009 | -0.0075 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0638 | 0.0550 | 0.0539 |
| corr, Spearman, raw heads | 0.0638 | 0.0784 | 0.0833 |
| mean predicted ($), served | -0.45 | 1.17 | 3.82 |
| mean predicted ($), raw heads | -2.82 | 6.52 | 18.00 |
| mean realised ($) | 3.45 | 5.16 | 6.84 |
| share predicted up, raw heads | 0.3117 | 0.5012 | 0.5971 |
| share realised up | 0.4965 | 0.4920 | 0.4878 |
| shrink beta (served = beta x raw, fit on cal) | 0.1605 | 0.1790 | 0.2124 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 94.89 | 117.97 | 135.99 |
| CRPSS vs constant variance | 0.0125 | 0.0083 | 0.0061 |
| NLL | 6.6334 | 6.8570 | 7.0319 |
| PIT KS | 0.0389 | 0.0457 | 0.0402 |
| var / err^2 Spearman | 0.2317 | 0.2018 | 0.1829 |
| coverage of the 90% interval | 0.8893 | 0.8892 | 0.8904 |
| width of the 90% interval ($) | 543.88 | 675.56 | 787.34 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0184 | [-0.0085, 0.0439] | NOISE |
| h1 | 0.0343 | [0.0060, 0.0638] | WORKS |
| h2 | 0.0326 | [0.0052, 0.0587] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.160 / h1 0.179 / h2 0.212) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6773 | 0.7165 | 0.5997 |
| abs(d h1) <= abs(d h2) | 0.7218 | 0.7968 | 0.5743 |
| full chain h0 <= h1 <= h2 | 0.4872 | 0.5721 | 0.3095 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6664 | 0.7227 | 0.6972 | 0.3632 |
| expected if the two signs were independent | 0.5285 | 0.5003 | 0.5082 | 0.1806 |

- P(up) unanimity (all three horizons call the same side): 0.4421

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0445 vs 0.0282 (+0.0163): beats, noise (boot z +0.57) | 0.0445 vs 0.0353 (+0.0092): beats, noise (boot z +0.58) | 0.0458 vs 0.0433 (+0.0025): beats, noise (boot z +0.11) |
| logreg_lags | direction/auc | 0.5267 vs 0.5321 (-0.0055): does not beat, noise (boot z -0.29) | 0.5386 vs 0.5466 (-0.0080): does not beat, noise (boot z -1.00) | 0.5378 vs 0.5469 (-0.0092): does not beat, noise (boot z -0.75) |
| logreg_lags | direction/brier | 0.2500 vs 0.2514 (+0.0014): beats, noise (DM z +0.91) | 0.2494 vs 0.2513 (+0.0018): beats, noise (DM z +1.05) | 0.2491 vs 0.2520 (+0.0029): beats, noise (DM z +1.35) |
| logreg_lags | direction/ece_pos | 0.0222 vs 0.0370 (+0.0147): beats, noise (boot z +1.25) | 0.0167 vs 0.0428 (+0.0261): beats (boot z +2.68) | 0.0153 vs 0.0529 (+0.0376): beats (boot z +4.10) |
| logreg_lags | direction/acc | 0.5224 vs 0.5127 (+0.0097): beats, noise (DM z +0.70) | 0.5188 vs 0.5131 (+0.0058): beats, noise (DM z +0.76) | 0.5218 vs 0.5145 (+0.0072): beats, noise (DM z +0.57) |
| logreg_lags | direction/bal_acc | 0.5221 vs 0.5135 (+0.0086): beats, noise (boot z +0.61) | 0.5213 vs 0.5164 (+0.0050): beats, noise (boot z +0.67) | 0.5228 vs 0.5195 (+0.0033): beats, noise (boot z +0.31) |
| class_prior | direction/mcc | 0.0445 vs 0.0000 (+0.0445): beats (boot z +2.31) | 0.0445 vs 0.0000 (+0.0445): beats (boot z +2.11) | 0.0458 vs 0.0000 (+0.0458): beats (boot z +2.32) |
| class_prior | direction/auc | 0.5267 vs 0.5000 (+0.0267): beats (boot z +2.17) | 0.5386 vs 0.5000 (+0.0386): beats (boot z +2.67) | 0.5378 vs 0.5000 (+0.0378): beats (boot z +2.90) |
| class_prior | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.71) | 0.2494 vs 0.2506 (+0.0012): beats (DM z +2.21) | 0.2491 vs 0.2508 (+0.0017): beats (DM z +2.47) |
| class_prior | direction/ece_pos | 0.0222 vs 0.0132 (-0.0090): does not beat, noise (boot z -0.75) | 0.0167 vs 0.0260 (+0.0093): beats, noise (boot z +1.47) | 0.0153 vs 0.0302 (+0.0149): beats, noise (boot z +1.94) |
| class_prior | direction/acc | 0.5224 vs 0.4973 (+0.0251): beats, noise (DM z +1.59) | 0.5188 vs 0.4911 (+0.0277): beats (DM z +2.03) | 0.5218 vs 0.4885 (+0.0333): beats, noise (DM z +1.92) |
| class_prior | direction/bal_acc | 0.5221 vs 0.5000 (+0.0221): beats (boot z +2.31) | 0.5213 vs 0.5000 (+0.0213): beats (boot z +2.11) | 0.5228 vs 0.5000 (+0.0228): beats (boot z +2.32) |
| zero_delta | delta/rmse | 184.50 vs 184.65 (+0.15, +0.08%): beats, noise (DM z +1.85) | 227.12 vs 227.35 (+0.24, +0.10%): beats, noise (DM z +1.74) | 260.74 vs 261.14 (+0.40, +0.15%): beats, noise (DM z +1.21) |
| zero_delta | delta/mae | 127.21 vs 127.43 (+0.23, +0.18%): beats (DM z +4.38) | 158.16 vs 158.51 (+0.35, +0.22%): beats (DM z +3.30) | 182.64 vs 183.19 (+0.55, +0.30%): beats (DM z +2.28) |
| mean_delta | delta/rmse | 184.50 vs 184.63 (+0.12, +0.07%): beats, noise (DM z +1.33) | 227.12 vs 227.30 (+0.19, +0.08%): beats, noise (DM z +1.22) | 260.74 vs 261.06 (+0.32, +0.12%): beats, noise (DM z +1.03) |
| mean_delta | delta/mae | 127.21 vs 127.46 (+0.25, +0.20%): beats (DM z +3.57) | 158.16 vs 158.58 (+0.42, +0.27%): beats (DM z +3.70) | 182.64 vs 183.33 (+0.69, +0.37%): beats (DM z +3.16) |
| const_var | variance/crps | 94.89 vs 96.09 (+1.20, +1.25%): beats (DM z +3.26) | 117.97 vs 118.96 (+0.99, +0.83%): beats (DM z +2.49) | 135.99 vs 136.82 (+0.83, +0.61%): beats, noise (DM z +1.58) |
| const_var | variance/nll | 6.6334 vs 6.7308 (+0.0974): beats (DM z +3.08) | 6.8570 vs 6.9427 (+0.0857): beats (DM z +2.68) | 7.0319 vs 7.0764 (+0.0445): beats, noise (DM z +1.19) |
| const_var | variance/pit_ks | 0.0389 vs 0.0327 (-0.0062): does not beat, noise (boot z -0.92) | 0.0457 vs 0.0368 (-0.0089): does not beat, noise (boot z -0.74) | 0.0402 vs 0.0354 (-0.0048): does not beat, noise (boot z -0.40) |
| const_var | variance/corr_var_err2_spearman | 0.2317 vs 0.0000 (+0.2317): beats (boot z +8.96) | 0.2018 vs 0.0000 (+0.2018): beats (boot z +7.18) | 0.1829 vs 0.0000 (+0.1829): beats (boot z +6.20) |

## Backtest (costs included)

- n_trades: 635
- total_return: -0.0188
- sharpe_net: -1.3748
- sharpe_gross: -1.3748
- sortino: -1.9077
- max_drawdown: 0.0762
- hit_rate: 0.5244
- hit_rate_gross: 0.5244
- profit_factor: 0.9703
- avg_hold_bars: 10.1118
- exposure: 0.4324
- turnover: 1254.6141
- fees_paid: 0.0000
- traded_notional: 12547423.1840
- breakeven_cost_bps: -0.2991
- gross_edge_per_trade_bps: -0.2623
- costs_paid: 0.0000
- gross_pnl: -187.6349
- net_pnl: -187.6349

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 86.2195, indicator 386.2061 (clip 20).
Clipped steps over the run: main 46.0000, indicator 42.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 86.2195 / 386.2061 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3009.0000 / 3311.0000 / 3542.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 39.7445 / 166.7766 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2981.0000 / 3327.0000 / 3512.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 23.0438 / 52.6483 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 2943.0000 / 3361.0000 / 3538.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.1112 / 103.3726 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3607.0000 / 4005.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 33.0647 / 114.8976 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 2977.0000 / 3320.0000 / 3567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 24.7241 / 74.5438 | 3.0000 / 8.0000 | 7.0% / 18.6% | 0.0000 | 3039.0000 / 3338.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.8632 / 63.2396 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3077.0000 / 3459.0000 / 3652.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.8637 / 79.5354 | 18.0000 / 9.0000 | 41.9% / 20.9% | 0.0000 | 3014.0000 / 3357.0000 / 3581.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 34.8262 / 59.1156 | 16.0000 / 11.0000 | 37.2% / 25.6% | 0.0000 | 2999.0000 / 3317.0000 / 3516.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.327 (corr skip/tower=-0.856), h1=0.696 (corr skip/tower=-0.026), h2=0.722 (corr skip/tower=-0.612).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-28T02:18:00 .. 2026-03-10T09:48:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.066, long_above 0.5260, short_below 0.4865, median 0.5022. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.88% | -1.37 | +7.62% | 635 |
| buy and hold | +7.70% | +4.57 | +11.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.60% .. +11.68%) | +0.71% | +0.64 | | |

The random null enters at the strategy's rate (0.0753 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 38% of its seeds on net return, 38% on net Sharpe and 38% on gross return.
