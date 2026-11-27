# Evaluation report - dev split - run `20261127T221646Z-e3f02624-61bd4fd1-var_context__f-5__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12037 | 12397 | 12743 |
| n_eff of the scored moves (n scored // bars ahead) | 1203 | 826 | 637 |
| true up-rate | 0.4614 | 0.4599 | 0.4567 |
| calls up (predicted up-rate) | 0.4332 | 0.5879 | 0.4880 |
| accuracy | 0.4982 | 0.5039 | 0.5153 |
| balanced accuracy | 0.4930 | 0.5110 | 0.5144 |
| precision (up) | 0.4534 | 0.4693 | 0.4714 |
| recall / sensitivity (up) | 0.4256 | 0.5998 | 0.5036 |
| specificity (down) | 0.5604 | 0.4223 | 0.5252 |
| F1 (up) | 0.4391 | 0.5266 | 0.4870 |
| MCC | -0.0141 | 0.0223 | 0.0287 |
| AUC | 0.4901 | 0.5214 | 0.5189 |
| Brier | 0.2500 | 0.2500 | 0.2498 |
| ECE (positive class) | 0.0386 | 0.0437 | 0.0436 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0386 | 0.0401 | 0.0433 |
| TP / FP / TN / FN | 2364 / 2850 / 3633 / 3190 | 3420 / 3868 / 2827 / 2282 | 2931 / 3287 / 3636 / 2889 |
| Gaussian readout: calls up | 0.3007 | 0.3348 | 0.3448 |
| Gaussian readout: MCC | 0.0262 | 0.0292 | 0.0309 |
| Gaussian readout: AUC | 0.5192 | 0.5160 | 0.5140 |
| Gaussian readout: Brier | 0.2498 | 0.2495 | 0.2495 |
| Gaussian readout: ECE | 0.0376 | 0.0377 | 0.0412 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 176.92 | 214.98 | 247.26 |
| RMSE ($), raw heads | 176.67 | 215.40 | 247.51 |
| RMSE ($), zero prediction | 176.99 | 215.16 | 247.49 |
| MAE ($), served | 126.89 | 154.45 | 178.39 |
| MAE ($), raw heads | 126.54 | 154.66 | 178.58 |
| MAE ($), zero prediction | 126.96 | 154.67 | 178.61 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0008 | 0.0017 | 0.0018 |
| skill vs zero, raw heads | 0.0036 | -0.0022 | -0.0002 |
| EV, served | 0.0006 | 0.0013 | 0.0014 |
| EV, raw heads | 0.0024 | -0.0038 | -0.0029 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0504 | 0.0407 | 0.0513 |
| corr, Spearman, raw heads | 0.0272 | 0.0233 | 0.0212 |
| mean predicted ($), served | -0.32 | -0.80 | -0.93 |
| mean predicted ($), raw heads | -3.13 | -4.01 | -7.16 |
| mean realised ($) | -7.53 | -11.29 | -15.06 |
| share predicted up, raw heads | 0.2942 | 0.3309 | 0.3411 |
| share realised up | 0.4647 | 0.4664 | 0.4646 |
| shrink beta (served = beta x raw, fit on cal) | 0.1011 | 0.1983 | 0.1304 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 92.32 | 112.83 | 130.74 |
| CRPSS vs constant variance | 0.0182 | 0.0185 | 0.0150 |
| NLL | 6.5565 | 6.7653 | 6.9280 |
| PIT KS | 0.0381 | 0.0394 | 0.0442 |
| var / err^2 Spearman | 0.2552 | 0.2477 | 0.2139 |
| coverage of the 90% interval | 0.9090 | 0.9087 | 0.9052 |
| width of the 90% interval ($) | 567.23 | 696.92 | 797.53 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0090 | [-0.0188, 0.0348] | NOISE |
| h1 | 0.0238 | [-0.0010, 0.0476] | NOISE |
| h2 | 0.0115 | [-0.0116, 0.0348] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.101 / h1 0.198 / h2 0.130) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8461 | 0.9395 | 0.5932 |
| abs(d h1) <= abs(d h2) | 0.6753 | 0.3897 | 0.5813 |
| full chain h0 <= h1 <= h2 | 0.5495 | 0.3369 | 0.3141 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6042 | 0.6468 | 0.6552 | 0.2755 |
| expected if the two signs were independent | 0.5280 | 0.4701 | 0.5042 | 0.1633 |

- P(up) unanimity (all three horizons call the same side): 0.3559

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0141 vs 0.0446 (-0.0587): does not beat, significantly worse (boot z -2.13) | 0.0223 vs 0.0304 (-0.0081): does not beat, noise (boot z -0.47) | 0.0287 vs 0.0389 (-0.0102): does not beat, noise (boot z -0.38) |
| logreg_lags | direction/auc | 0.4901 vs 0.5280 (-0.0379): does not beat, significantly worse (boot z -2.02) | 0.5214 vs 0.5316 (-0.0102): does not beat, noise (boot z -0.92) | 0.5189 vs 0.5353 (-0.0164): does not beat, noise (boot z -1.00) |
| logreg_lags | direction/brier | 0.2500 vs 0.2513 (+0.0013): beats, noise (DM z +1.07) | 0.2500 vs 0.2511 (+0.0011): beats, noise (DM z +0.87) | 0.2498 vs 0.2514 (+0.0016): beats, noise (DM z +1.06) |
| logreg_lags | direction/ece_pos | 0.0386 vs 0.0572 (+0.0187): beats (boot z +3.36) | 0.0437 vs 0.0621 (+0.0184): beats (boot z +3.27) | 0.0436 vs 0.0659 (+0.0224): beats (boot z +4.80) |
| logreg_lags | direction/acc | 0.4982 vs 0.5172 (-0.0189): does not beat, noise (DM z -1.28) | 0.5039 vs 0.5084 (-0.0045): does not beat, noise (DM z -0.53) | 0.5153 vs 0.5084 (+0.0069): beats, noise (DM z +0.52) |
| logreg_lags | direction/bal_acc | 0.4930 vs 0.5222 (-0.0292): does not beat, significantly worse (boot z -2.13) | 0.5110 vs 0.5150 (-0.0040): does not beat, noise (boot z -0.47) | 0.5144 vs 0.5190 (-0.0046): does not beat, noise (boot z -0.35) |
| class_prior | direction/mcc | -0.0141 vs 0.0000 (-0.0141): does not beat, noise (boot z -0.78) | 0.0223 vs 0.0000 (+0.0223): beats, noise (boot z +1.10) | 0.0287 vs 0.0000 (+0.0287): beats, noise (boot z +1.49) |
| class_prior | direction/auc | 0.4901 vs 0.5000 (-0.0099): does not beat, noise (boot z -0.87) | 0.5214 vs 0.5000 (+0.0214): beats, noise (boot z +1.63) | 0.5189 vs 0.5000 (+0.0189): beats, noise (boot z +1.50) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0001): beats (DM z +3.22) | 0.2500 vs 0.2501 (+0.0000): beats, noise (DM z +0.07) | 0.2498 vs 0.2503 (+0.0004): beats, noise (DM z +1.75) |
| class_prior | direction/ece_pos | 0.0386 vs 0.0397 (+0.0011): beats, noise (boot z +1.14) | 0.0437 vs 0.0407 (-0.0030): does not beat, significantly worse (boot z -3.55) | 0.0436 vs 0.0461 (+0.0025): beats (boot z +3.81) |
| class_prior | direction/acc | 0.4982 vs 0.4614 (+0.0368): beats (DM z +2.37) | 0.5039 vs 0.4599 (+0.0440): beats (DM z +3.01) | 0.5153 vs 0.4567 (+0.0586): beats (DM z +3.21) |
| class_prior | direction/bal_acc | 0.4930 vs 0.5000 (-0.0070): does not beat, noise (boot z -0.78) | 0.5110 vs 0.5000 (+0.0110): beats, noise (boot z +1.10) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.49) |
| zero_delta | delta/rmse | 176.92 vs 176.99 (+0.07, +0.04%): beats (DM z +2.40) | 214.98 vs 215.16 (+0.18, +0.09%): beats, noise (DM z +1.28) | 247.26 vs 247.49 (+0.23, +0.09%): beats, noise (DM z +1.84) |
| zero_delta | delta/mae | 126.89 vs 126.96 (+0.07, +0.06%): beats (DM z +3.84) | 154.45 vs 154.67 (+0.21, +0.14%): beats (DM z +2.17) | 178.39 vs 178.61 (+0.22, +0.12%): beats (DM z +2.49) |
| mean_delta | delta/rmse | 176.92 vs 177.03 (+0.11, +0.06%): beats (DM z +2.88) | 214.98 vs 215.24 (+0.26, +0.12%): beats, noise (DM z +1.72) | 247.26 vs 247.61 (+0.35, +0.14%): beats (DM z +2.37) |
| mean_delta | delta/mae | 126.89 vs 127.03 (+0.14, +0.11%): beats (DM z +4.70) | 154.45 vs 154.77 (+0.31, +0.20%): beats (DM z +2.85) | 178.39 vs 178.75 (+0.35, +0.20%): beats (DM z +3.14) |
| const_var | variance/crps | 92.32 vs 94.03 (+1.71, +1.82%): beats (DM z +7.36) | 112.83 vs 114.96 (+2.13, +1.85%): beats (DM z +7.09) | 130.74 vs 132.73 (+1.99, +1.50%): beats (DM z +5.33) |
| const_var | variance/nll | 6.5565 vs 6.6982 (+0.1417): beats (DM z +6.53) | 6.7653 vs 6.8900 (+0.1248): beats (DM z +5.57) | 6.9280 vs 7.0321 (+0.1041): beats (DM z +4.49) |
| const_var | variance/pit_ks | 0.0381 vs 0.0413 (+0.0033): beats, noise (boot z +0.44) | 0.0394 vs 0.0453 (+0.0060): beats, noise (boot z +0.73) | 0.0442 vs 0.0478 (+0.0036): beats, noise (boot z +0.47) |
| const_var | variance/corr_var_err2_spearman | 0.2552 vs 0.0000 (+0.2552): beats (boot z +11.25) | 0.2477 vs 0.0000 (+0.2477): beats (boot z +9.68) | 0.2139 vs 0.0000 (+0.2139): beats (boot z +7.67) |

## Backtest (costs included)

- n_trades: 1056
- total_return: 0.0506
- sharpe_net: 3.6679
- sharpe_gross: 3.6679
- sortino: 5.1603
- max_drawdown: 0.0857
- hit_rate: 0.5568
- hit_rate_gross: 0.5568
- profit_factor: 1.0524
- avg_hold_bars: 7.5028
- exposure: 0.5336
- turnover: 2142.3470
- fees_paid: 0.0000
- traded_notional: 21422796.7025
- breakeven_cost_bps: 0.4725
- gross_edge_per_trade_bps: 0.5007
- costs_paid: 0.0000
- gross_pnl: 506.1164
- net_pnl: 506.1164

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 473.0912, indicator 233.2879 (clip 20).
Clipped steps over the run: main 24.0000, indicator 42.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.0429 / 7.9448 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3455.0000 / 3751.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.7843 / 18.5428 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3442.0000 / 3729.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.3304 / 29.6578 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3432.0000 / 3742.0000 / 3893.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.4457 / 22.1037 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4118.0000 / 4456.0000 / 4710.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.3898 / 27.2294 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3464.0000 / 3746.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.3865 / 47.1791 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3493.0000 / 3745.0000 / 3960.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 473.0912 / 201.3913 | 4.0000 / 3.0000 | 9.3% / 7.0% | 0.0000 | 3548.0000 / 3804.0000 / 3977.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.5164 / 30.7819 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3419.0000 / 3711.0000 / 3886.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 28.1057 / 161.5801 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3451.0000 / 3707.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 68.0324 / 159.1996 | 10.0000 / 11.0000 | 23.3% / 25.6% | 0.0000 | 3447.0000 / 3711.0000 / 3888.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 35.2249 / 233.2879 | 7.0000 / 14.0000 | 16.3% / 32.6% | 0.0000 | 3382.0000 / 3710.0000 / 3921.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.856 (corr skip/tower=-0.895), h1=0.409 (corr skip/tower=-0.037), h2=0.401 (corr skip/tower=-0.639).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-31T21:57:00 .. 2026-06-11T05:27:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5749, long_above 0.5109, short_below 0.4919, median 0.5005. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.06% | +3.67 | +8.57% | 1056 |
| buy and hold | -15.27% | -8.60 | +20.26% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -12.98% .. +15.02%) | -0.13% | -0.10 | | |

The random null enters at the strategy's rate (0.1524 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 74% of its seeds on net return, 72% on net Sharpe and 74% on gross return.
