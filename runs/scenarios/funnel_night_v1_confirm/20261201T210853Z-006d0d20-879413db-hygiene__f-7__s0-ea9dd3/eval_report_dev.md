# Evaluation report - dev split - run `20261201T210853Z-006d0d20-879413db-hygiene__f-7__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.2973 | 0.3003 | 0.2693 |
| accuracy | 0.5211 | 0.5200 | 0.5180 |
| balanced accuracy | 0.5270 | 0.5261 | 0.5243 |
| precision (up) | 0.5597 | 0.5588 | 0.5587 |
| recall / sensitivity (up) | 0.3235 | 0.3257 | 0.2929 |
| specificity (down) | 0.7305 | 0.7266 | 0.7557 |
| F1 (up) | 0.4100 | 0.4115 | 0.3843 |
| MCC | 0.0590 | 0.0570 | 0.0547 |
| AUC | 0.5431 | 0.5397 | 0.5426 |
| Brier | 0.2492 | 0.2492 | 0.2492 |
| ECE (positive class) | 0.0203 | 0.0212 | 0.0207 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 1509 / 1187 / 3217 / 3156 | 1697 / 1340 / 3562 / 3514 | 1619 / 1279 / 3956 / 3909 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7834 | 0.8462 | 0.8039 |
| Gaussian readout of the raw heads: MCC | 0.0275 | 0.0150 | 0.0652 |
| Gaussian readout of the raw heads: AUC | 0.5183 | 0.5322 | 0.5407 |
| Gaussian readout of the raw heads: Brier | 0.2516 | 0.2516 | 0.2505 |
| Gaussian readout of the raw heads: ECE | 0.0354 | 0.0503 | 0.0415 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.76 | 142.07 | 162.99 |
| RMSE ($), raw heads | 116.16 | 142.81 | 164.29 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.81 | 96.49 | 111.55 |
| MAE ($), raw heads | 78.60 | 97.95 | 113.49 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0069 | -0.0104 | -0.0160 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0009 | 0.0032 | -0.0027 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0517 | 0.0762 | 0.0735 |
| corr, Spearman, raw heads | 0.0367 | 0.0560 | 0.0672 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 9.43 | 17.31 | 19.84 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.8059 | 0.8612 | 0.8163 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.78 | 72.83 | 85.00 |
| CRPSS vs constant variance | 0.0930 | 0.0871 | 0.0739 |
| NLL | 6.0996 | 6.3068 | 6.4739 |
| PIT KS | 0.0810 | 0.0853 | 0.0977 |
| var / err^2 Spearman | 0.3025 | 0.2915 | 0.2791 |
| coverage of the 90% interval | 0.8929 | 0.8898 | 0.8882 |
| width of the 90% interval ($) | 345.90 | 428.21 | 494.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0491 | [0.0044, 0.0884] | WORKS |
| h1 | 0.0455 | [-0.0058, 0.0906] | NOISE |
| h2 | 0.0562 | [0.0077, 0.1010] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8659 | n/a (beta = 0: served delta is 0) | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.6418 | n/a (beta = 0: served delta is 0) | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.5400 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3397 | 0.3374 | 0.3754 | 0.2594 |
| expected if the two signs were independent | 0.3532 | 0.3347 | 0.3382 | 0.2489 |

- P(up) unanimity (all three horizons call the same side): 0.9287

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0590 vs 0.0594 (-0.0004): does not beat, noise (boot z -0.08) | 0.0570 vs 0.0448 (+0.0122): beats, noise (boot z +1.57) | 0.0547 vs 0.0618 (-0.0071): does not beat, noise (boot z -0.63) |
| logreg_lags | direction/auc | 0.5431 vs 0.5461 (-0.0030): does not beat, noise (boot z -0.86) | 0.5397 vs 0.5450 (-0.0054): does not beat, noise (boot z -1.36) | 0.5426 vs 0.5451 (-0.0025): does not beat, noise (boot z -0.57) |
| logreg_lags | direction/brier | 0.2492 vs 0.2491 (-0.0001): does not beat, noise (DM z -0.79) | 0.2492 vs 0.2492 (-0.0000): does not beat, noise (DM z -0.15) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.24) |
| logreg_lags | direction/ece_pos | 0.0203 vs 0.0228 (+0.0024): beats, noise (boot z +0.93) | 0.0212 vs 0.0262 (+0.0050): beats, noise (boot z +0.90) | 0.0207 vs 0.0289 (+0.0082): beats, noise (boot z +1.38) |
| logreg_lags | direction/acc | 0.5211 vs 0.5197 (+0.0014): beats, noise (DM z +0.57) | 0.5200 vs 0.5114 (+0.0086): beats (DM z +2.04) | 0.5180 vs 0.5163 (+0.0017): beats, noise (DM z +0.31) |
| logreg_lags | direction/bal_acc | 0.5270 vs 0.5264 (+0.0006): beats, noise (boot z +0.26) | 0.5261 vs 0.5193 (+0.0069): beats, noise (boot z +1.84) | 0.5243 vs 0.5246 (-0.0003): does not beat, noise (boot z -0.06) |
| class_prior | direction/mcc | 0.0590 vs 0.0000 (+0.0590): beats (boot z +2.32) | 0.0570 vs 0.0000 (+0.0570): beats (boot z +2.08) | 0.0547 vs 0.0000 (+0.0547): beats (boot z +1.98) |
| class_prior | direction/auc | 0.5431 vs 0.5000 (+0.0431): beats (boot z +2.77) | 0.5397 vs 0.5000 (+0.0397): beats (boot z +2.35) | 0.5426 vs 0.5000 (+0.0426): beats (boot z +2.42) |
| class_prior | direction/brier | 0.2492 vs 0.2499 (+0.0008): beats, noise (DM z +1.42) | 0.2492 vs 0.2499 (+0.0007): beats, noise (DM z +1.22) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.39) |
| class_prior | direction/ece_pos | 0.0203 vs 0.0117 (-0.0087): does not beat, noise (boot z -1.77) | 0.0212 vs 0.0127 (-0.0085): does not beat, noise (boot z -1.54) | 0.0207 vs 0.0133 (-0.0074): does not beat, noise (boot z -1.30) |
| class_prior | direction/acc | 0.5211 vs 0.5144 (+0.0067): beats, noise (DM z +0.30) | 0.5200 vs 0.5153 (+0.0047): beats, noise (DM z +0.19) | 0.5180 vs 0.5136 (+0.0044): beats, noise (DM z +0.16) |
| class_prior | direction/bal_acc | 0.5270 vs 0.5000 (+0.0270): beats (boot z +2.33) | 0.5261 vs 0.5000 (+0.0261): beats (boot z +2.09) | 0.5243 vs 0.5000 (+0.0243): beats (boot z +1.99) |
| zero_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): does not beat | 142.07 vs 142.07 (+0.00, +0.00%): does not beat | 162.99 vs 162.99 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): does not beat | 96.49 vs 96.49 (+0.00, +0.00%): does not beat | 111.55 vs 111.55 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): beats, noise (DM z +0.18) | 142.07 vs 142.07 (+0.00, +0.00%): beats, noise (DM z +0.20) | 162.99 vs 162.99 (+0.00, +0.00%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): beats, noise (DM z +1.42) | 96.49 vs 96.49 (+0.00, +0.00%): beats, noise (DM z +0.81) | 111.55 vs 111.56 (+0.00, +0.00%): beats, noise (DM z +1.07) |
| const_var | variance/crps | 58.78 vs 64.81 (+6.03, +9.30%): beats (DM z +23.56) | 72.83 vs 79.77 (+6.95, +8.71%): beats (DM z +18.40) | 85.00 vs 91.79 (+6.78, +7.39%): beats (DM z +16.51) |
| const_var | variance/nll | 6.0996 vs 6.2818 (+0.1821): beats (DM z +11.58) | 6.3068 vs 6.4835 (+0.1767): beats (DM z +10.49) | 6.4739 vs 6.6214 (+0.1475): beats (DM z +10.48) |
| const_var | variance/pit_ks | 0.0810 vs 0.1504 (+0.0694): beats (boot z +20.53) | 0.0853 vs 0.1487 (+0.0634): beats (boot z +18.80) | 0.0977 vs 0.1489 (+0.0512): beats (boot z +18.01) |
| const_var | variance/corr_var_err2_spearman | 0.3025 vs 0.0000 (+0.3025): beats (boot z +12.28) | 0.2915 vs 0.0000 (+0.2915): beats (boot z +10.46) | 0.2791 vs 0.0000 (+0.2791): beats (boot z +9.32) |

## Backtest (costs included)

- n_trades: 389
- total_return: 0.0530
- sharpe_net: 7.6601
- sharpe_gross: 7.6601
- sortino: 10.7447
- max_drawdown: 0.0230
- hit_rate: 0.5733
- hit_rate_gross: 0.5733
- profit_factor: 1.2074
- avg_hold_bars: 13.0900
- exposure: 0.3429
- turnover: 797.6689
- fees_paid: 0.0000
- traded_notional: 7976375.3875
- breakeven_cost_bps: 1.3295
- gross_edge_per_trade_bps: 1.3478
- costs_paid: 0.0000
- gross_pnl: 530.2363
- net_pnl: 530.2363

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 110.9162, indicator 188.5140 (clip 20).
Clipped steps over the run: main 12.0000, indicator 19.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.5109 / 10.7232 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3871.0000 / 4122.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.0953 / 10.8470 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3865.0000 / 4174.0000 / 4283.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2965 / 1.6836 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3881.0000 / 4114.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.2562 / 37.4928 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4680.0000 / 4993.0000 / 5108.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.1678 / 22.5120 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3880.0000 / 4130.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.5309 / 54.8463 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3898.0000 / 4108.0000 / 4254.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.7988 / 61.6951 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3997.0000 / 4275.0000 / 4417.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 110.9162 / 188.5140 | 10.0000 / 9.0000 | 23.3% / 20.9% | 0.0000 | 3888.0000 / 4166.0000 / 4259.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.964 (corr skip/tower=0.506), h1=0.930 (corr skip/tower=0.635), h2=0.886 (corr skip/tower=0.509).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5438, long_above 0.5155, short_below 0.4742, median 0.4906. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.30% | +7.66 | +2.30% | 389 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.11% .. +5.78%) | -0.51% | -0.87 | | |

The random null enters at the strategy's rate (0.0399 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 94% of its seeds on net return, 92% on net Sharpe and 94% on gross return.
