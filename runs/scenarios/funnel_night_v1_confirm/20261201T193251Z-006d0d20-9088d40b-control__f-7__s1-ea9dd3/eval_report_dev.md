# Evaluation report - dev split - run `20261201T193251Z-006d0d20-9088d40b-control__f-7__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.7381 | 0.2453 | 0.1644 |
| accuracy | 0.5094 | 0.5121 | 0.4989 |
| balanced accuracy | 0.5026 | 0.5199 | 0.5081 |
| precision (up) | 0.5161 | 0.5558 | 0.5382 |
| recall / sensitivity (up) | 0.7406 | 0.2646 | 0.1722 |
| specificity (down) | 0.2645 | 0.7752 | 0.8439 |
| F1 (up) | 0.6083 | 0.3586 | 0.2609 |
| MCC | 0.0059 | 0.0463 | 0.0218 |
| AUC | 0.5097 | 0.5331 | 0.5019 |
| Brier | 0.2500 | 0.2499 | 0.2501 |
| ECE (positive class) | 0.0143 | 0.0172 | 0.0165 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 3455 / 3239 / 1165 / 1210 | 1379 / 1102 / 3800 / 3832 | 952 / 817 / 4418 / 4576 |
| Gaussian readout: calls up | 0.3923 | 0.2705 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0180 | 0.0295 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5061 | 0.5144 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2501 | 0.2500 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0167 | 0.0169 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3923 | 0.2705 | 0.1646 |
| Gaussian readout of the raw heads: MCC | 0.0180 | 0.0295 | 0.0466 |
| Gaussian readout of the raw heads: AUC | 0.5061 | 0.5144 | 0.5367 |
| Gaussian readout of the raw heads: Brier | 0.2515 | 0.2529 | 0.2563 |
| Gaussian readout of the raw heads: ECE | 0.0283 | 0.0441 | 0.0798 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.77 | 142.04 | 162.99 |
| RMSE ($), raw heads | 116.28 | 142.81 | 164.41 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.88 | 96.48 | 111.55 |
| MAE ($), raw heads | 78.52 | 97.62 | 114.15 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0002 | 0.0004 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0090 | -0.0105 | -0.0175 |
| EV, served | -0.0001 | 0.0005 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0087 | -0.0064 | 0.0022 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0144 | 0.0371 | 0.0835 |
| corr, Spearman, raw heads | 0.0065 | 0.0328 | 0.0664 |
| mean predicted ($), served | -0.46 | -0.49 | 0.00 |
| mean predicted ($), raw heads | -1.52 | -8.33 | -21.87 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.3798 | 0.2598 | 0.1588 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.2988 | 0.0586 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.44 | 74.11 | 84.91 |
| CRPSS vs constant variance | 0.0675 | 0.0710 | 0.0749 |
| NLL | 6.1483 | 6.3387 | 6.4762 |
| PIT KS | 0.1067 | 0.0987 | 0.0887 |
| var / err^2 Spearman | 0.2656 | 0.2608 | 0.2366 |
| coverage of the 90% interval | 0.8923 | 0.8898 | 0.8882 |
| width of the 90% interval ($) | 345.52 | 428.56 | 494.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0191 | [-0.0154, 0.0483] | NOISE |
| h1 | 0.0114 | [-0.0263, 0.0414] | NOISE |
| h2 | -0.0265 | [-0.0630, 0.0090] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.299 / h1 0.059 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8020 | 0.0964 | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.8640 | n/a (beta = 0: served delta is 0) | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.7202 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4142 | 0.7547 | 0.8211 | 0.2424 |
| expected if the two signs were independent | 0.4354 | 0.6276 | 0.7344 | 0.2014 |

- P(up) unanimity (all three horizons call the same side): 0.2628

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0059 vs 0.0594 (-0.0536): does not beat, noise (boot z -1.68) | 0.0463 vs 0.0448 (+0.0015): beats, noise (boot z +0.06) | 0.0218 vs 0.0618 (-0.0400): does not beat, noise (boot z -1.62) |
| logreg_lags | direction/auc | 0.5097 vs 0.5461 (-0.0364): does not beat, noise (boot z -1.76) | 0.5331 vs 0.5450 (-0.0119): does not beat, noise (boot z -0.77) | 0.5019 vs 0.5451 (-0.0431): does not beat, significantly worse (boot z -2.12) |
| logreg_lags | direction/brier | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -1.54) | 0.2499 vs 0.2492 (-0.0007): does not beat, noise (DM z -1.11) | 0.2501 vs 0.2493 (-0.0008): does not beat, noise (DM z -1.03) |
| logreg_lags | direction/ece_pos | 0.0143 vs 0.0228 (+0.0084): beats, noise (boot z +1.61) | 0.0172 vs 0.0262 (+0.0091): beats, noise (boot z +0.90) | 0.0165 vs 0.0289 (+0.0123): beats, noise (boot z +1.94) |
| logreg_lags | direction/acc | 0.5094 vs 0.5197 (-0.0103): does not beat, noise (DM z -0.53) | 0.5121 vs 0.5114 (+0.0007): beats, noise (DM z +0.07) | 0.4989 vs 0.5163 (-0.0174): does not beat, noise (DM z -1.76) |
| logreg_lags | direction/bal_acc | 0.5026 vs 0.5264 (-0.0238): does not beat, noise (boot z -1.70) | 0.5199 vs 0.5193 (+0.0007): beats, noise (boot z +0.07) | 0.5081 vs 0.5246 (-0.0165): does not beat, noise (boot z -1.71) |
| class_prior | direction/mcc | 0.0059 vs 0.0000 (+0.0059): beats, noise (boot z +0.30) | 0.0463 vs 0.0000 (+0.0463): beats (boot z +2.08) | 0.0218 vs 0.0000 (+0.0218): beats, noise (boot z +1.10) |
| class_prior | direction/auc | 0.5097 vs 0.5000 (+0.0097): beats, noise (boot z +0.74) | 0.5331 vs 0.5000 (+0.0331): beats (boot z +2.31) | 0.5019 vs 0.5000 (+0.0019): beats, noise (boot z +0.15) |
| class_prior | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.95) | 0.2499 vs 0.2499 (+0.0000): beats, noise (DM z +0.12) | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.72) |
| class_prior | direction/ece_pos | 0.0143 vs 0.0117 (-0.0027): does not beat, noise (boot z -0.79) | 0.0172 vs 0.0127 (-0.0045): does not beat, noise (boot z -0.63) | 0.0165 vs 0.0133 (-0.0033): does not beat, noise (boot z -1.05) |
| class_prior | direction/acc | 0.5094 vs 0.5144 (-0.0050): does not beat, noise (DM z -0.45) | 0.5121 vs 0.5153 (-0.0032): does not beat, noise (DM z -0.12) | 0.4989 vs 0.5136 (-0.0147): does not beat, noise (DM z -0.49) |
| class_prior | direction/bal_acc | 0.5026 vs 0.5000 (+0.0026): beats, noise (boot z +0.30) | 0.5199 vs 0.5000 (+0.0199): beats (boot z +2.08) | 0.5081 vs 0.5000 (+0.0081): beats, noise (boot z +1.09) |
| zero_delta | delta/rmse | 115.77 vs 115.76 (-0.01, -0.01%): does not beat, noise (DM z -0.09) | 142.04 vs 142.07 (+0.03, +0.02%): beats, noise (DM z +0.89) | 162.99 vs 162.99 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 77.88 vs 77.81 (-0.07, -0.09%): does not beat, noise (DM z -1.01) | 96.48 vs 96.49 (+0.01, +0.01%): beats, noise (DM z +0.47) | 111.55 vs 111.55 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 115.77 vs 115.76 (-0.01, -0.01%): does not beat, noise (DM z -0.08) | 142.04 vs 142.07 (+0.03, +0.02%): beats, noise (DM z +0.93) | 162.99 vs 162.99 (+0.00, +0.00%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 77.88 vs 77.81 (-0.07, -0.09%): does not beat, noise (DM z -0.99) | 96.48 vs 96.49 (+0.01, +0.01%): beats, noise (DM z +0.58) | 111.55 vs 111.56 (+0.00, +0.00%): beats, noise (DM z +1.07) |
| const_var | variance/crps | 60.44 vs 64.81 (+4.37, +6.75%): beats (DM z +20.50) | 74.11 vs 79.77 (+5.66, +7.10%): beats (DM z +15.32) | 84.91 vs 91.79 (+6.88, +7.49%): beats (DM z +13.41) |
| const_var | variance/nll | 6.1483 vs 6.2818 (+0.1334): beats (DM z +12.86) | 6.3387 vs 6.4835 (+0.1448): beats (DM z +9.76) | 6.4762 vs 6.6214 (+0.1452): beats (DM z +6.95) |
| const_var | variance/pit_ks | 0.1067 vs 0.1504 (+0.0437): beats (boot z +14.92) | 0.0987 vs 0.1487 (+0.0500): beats (boot z +14.62) | 0.0887 vs 0.1489 (+0.0602): beats (boot z +13.75) |
| const_var | variance/corr_var_err2_spearman | 0.2656 vs 0.0000 (+0.2656): beats (boot z +12.06) | 0.2608 vs 0.0000 (+0.2608): beats (boot z +10.90) | 0.2366 vs 0.0000 (+0.2366): beats (boot z +9.17) |

## Backtest (costs included)

- n_trades: 634
- total_return: 0.0312
- sharpe_net: 4.3898
- sharpe_gross: 4.3898
- sortino: 6.2184
- max_drawdown: 0.0286
- hit_rate: 0.5568
- hit_rate_gross: 0.5568
- profit_factor: 1.0862
- avg_hold_bars: 8.3785
- exposure: 0.3577
- turnover: 1277.6034
- fees_paid: 0.0000
- traded_notional: 12776058.5022
- breakeven_cost_bps: 0.4877
- gross_edge_per_trade_bps: 0.4981
- costs_paid: 0.0000
- gross_pnl: 311.5187
- net_pnl: 311.5187

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 36.7741, indicator 384.8720 (clip 20).
Clipped steps over the run: main 6.0000, indicator 32.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.7741 / 17.2265 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3906.0000 / 4128.0000 / 4273.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0008 / 8.6225 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4149.0000 / 4260.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.1019 / 2.4907 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3863.0000 / 4144.0000 / 4233.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.5558 / 3.6138 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4664.0000 / 4976.0000 / 5131.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.9314 / 50.0926 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3882.0000 / 4128.0000 / 4259.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 8.0589 / 17.2173 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3889.0000 / 4104.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 30.3360 / 63.6140 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 4063.0000 / 4269.0000 / 4484.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 35.2749 / 193.7080 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3891.0000 / 4129.0000 / 4268.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 16.4636 / 38.0172 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3878.0000 / 4116.0000 / 4252.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 28.8538 / 71.2756 | 1.0000 / 8.0000 | 2.3% / 18.6% | 0.0000 | 3911.0000 / 4092.0000 / 4257.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 25.6619 / 384.8720 | 1.0000 / 11.0000 | 2.3% / 25.6% | 0.0000 | 3848.0000 / 4092.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.104 (corr skip/tower=-0.864), h1=0.413 (corr skip/tower=-0.827), h2=0.916 (corr skip/tower=-0.659).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5185, long_above 0.5015, short_below 0.4943, median 0.4972. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.12% | +4.39 | +2.86% | 634 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.24% .. +5.22%) | -0.47% | -0.83 | | |

The random null enters at the strategy's rate (0.0665 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 84% of its seeds on net return, 81% on net Sharpe and 84% on gross return.
