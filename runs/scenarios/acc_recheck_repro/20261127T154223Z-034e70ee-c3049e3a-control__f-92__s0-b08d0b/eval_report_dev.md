# Evaluation report - dev split - run `20261127T154223Z-034e70ee-c3049e3a-control__f-92__s0-b08d0b`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9392 | 10127 | 10722 |
| n_eff of the scored moves (n scored // bars ahead) | 939 | 675 | 536 |
| true up-rate | 0.4856 | 0.4794 | 0.4808 |
| calls up (predicted up-rate) | 0.6353 | 0.5835 | 0.6385 |
| accuracy | 0.4953 | 0.5025 | 0.5006 |
| balanced accuracy | 0.4992 | 0.5060 | 0.5059 |
| precision (up) | 0.4850 | 0.4845 | 0.4854 |
| recall / sensitivity (up) | 0.6345 | 0.5897 | 0.6446 |
| specificity (down) | 0.3639 | 0.4222 | 0.3672 |
| F1 (up) | 0.5498 | 0.5320 | 0.5538 |
| MCC | -0.0017 | 0.0121 | 0.0123 |
| AUC | 0.4974 | 0.5273 | 0.5120 |
| Brier | 0.2500 | 0.2496 | 0.2500 |
| ECE (positive class) | 0.0144 | 0.0227 | 0.0193 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0206 | 0.0192 |
| TP / FP / TN / FN | 2894 / 3073 / 1758 / 1667 | 2863 / 3046 / 2226 / 1992 | 3323 / 3523 / 2044 / 1832 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7764 | 0.7143 | 0.6869 |
| Gaussian readout of the raw heads: MCC | 0.0250 | 0.0048 | 0.0250 |
| Gaussian readout of the raw heads: AUC | 0.5227 | 0.5198 | 0.5327 |
| Gaussian readout of the raw heads: Brier | 0.2545 | 0.2559 | 0.2552 |
| Gaussian readout of the raw heads: ECE | 0.0587 | 0.0706 | 0.0698 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 43.32 | 54.31 | 63.40 |
| RMSE ($), raw heads | 43.47 | 54.42 | 63.71 |
| RMSE ($), zero prediction | 43.32 | 54.31 | 63.40 |
| MAE ($), served | 26.28 | 31.98 | 36.80 |
| MAE ($), raw heads | 26.40 | 32.22 | 37.06 |
| MAE ($), zero prediction | 26.28 | 31.98 | 36.80 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0067 | -0.0040 | -0.0097 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0012 | 0.0017 | -0.0039 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0258 | 0.0538 | 0.0352 |
| corr, Spearman, raw heads | 0.0399 | 0.0324 | 0.0402 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 2.12 | 2.49 | 2.80 |
| mean realised ($) | -1.39 | -2.08 | -2.78 |
| share predicted up, raw heads | 0.7678 | 0.7021 | 0.6730 |
| share realised up | 0.4734 | 0.4754 | 0.4770 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 19.86 | 24.29 | 28.04 |
| CRPSS vs constant variance | 0.0337 | 0.0317 | 0.0280 |
| NLL | 5.2873 | 5.5420 | 5.8411 |
| PIT KS | 0.0273 | 0.0346 | 0.0317 |
| var / err^2 Spearman | 0.2971 | 0.2982 | 0.2792 |
| coverage of the 90% interval | 0.9029 | 0.8991 | 0.8971 |
| width of the 90% interval ($) | 120.16 | 145.17 | 166.70 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0104 | [-0.0401, 0.0203] | NOISE |
| h1 | 0.0432 | [0.0136, 0.0710] | WORKS |
| h2 | -0.0035 | [-0.0353, 0.0249] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7257 | n/a (beta = 0: served delta is 0) | 0.5983 |
| abs(d h1) <= abs(d h2) | 0.6949 | n/a (beta = 0: served delta is 0) | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.4697 | n/a (beta = 0: served delta is 0) | 0.3054 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7580 | 0.7358 | 0.7462 | 0.4926 |
| expected if the two signs were independent | 0.5686 | 0.5321 | 0.5455 | 0.2753 |

- P(up) unanimity (all three horizons call the same side): 0.5656

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0017 vs 0.0646 (-0.0663): does not beat, significantly worse (boot z -2.53) | 0.0121 vs 0.0750 (-0.0629): does not beat, significantly worse (boot z -2.83) | 0.0123 vs 0.0755 (-0.0632): does not beat, significantly worse (boot z -2.15) |
| logreg_lags | direction/auc | 0.4974 vs 0.5596 (-0.0622): does not beat, significantly worse (boot z -3.44) | 0.5273 vs 0.5695 (-0.0423): does not beat, significantly worse (boot z -3.06) | 0.5120 vs 0.5730 (-0.0610): does not beat, significantly worse (boot z -3.33) |
| logreg_lags | direction/brier | 0.2500 vs 0.2488 (-0.0012): does not beat, noise (DM z -0.92) | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -0.34) | 0.2500 vs 0.2489 (-0.0011): does not beat, noise (DM z -0.59) |
| logreg_lags | direction/ece_pos | 0.0144 vs 0.0315 (+0.0171): beats (boot z +2.65) | 0.0227 vs 0.0409 (+0.0181): beats (boot z +3.37) | 0.0193 vs 0.0445 (+0.0252): beats (boot z +3.07) |
| logreg_lags | direction/acc | 0.4953 vs 0.5244 (-0.0291): does not beat, significantly worse (DM z -2.19) | 0.5025 vs 0.5260 (-0.0235): does not beat, significantly worse (DM z -2.07) | 0.5006 vs 0.5237 (-0.0231): does not beat, noise (DM z -1.65) |
| logreg_lags | direction/bal_acc | 0.4992 vs 0.5299 (-0.0307): does not beat, significantly worse (boot z -2.49) | 0.5060 vs 0.5344 (-0.0284): does not beat, significantly worse (boot z -2.68) | 0.5059 vs 0.5330 (-0.0272): does not beat, significantly worse (boot z -2.02) |
| class_prior | direction/mcc | -0.0017 vs 0.0000 (-0.0017): does not beat, noise (boot z -0.08) | 0.0121 vs 0.0000 (+0.0121): beats, noise (boot z +0.62) | 0.0123 vs 0.0000 (+0.0123): beats, noise (boot z +0.62) |
| class_prior | direction/auc | 0.4974 vs 0.5000 (-0.0026): does not beat, noise (boot z -0.20) | 0.5273 vs 0.5000 (+0.0273): beats (boot z +2.12) | 0.5120 vs 0.5000 (+0.0120): beats, noise (boot z +0.91) |
| class_prior | direction/brier | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +1.59) | 0.2496 vs 0.2506 (+0.0010): beats (DM z +2.84) | 0.2500 vs 0.2507 (+0.0007): beats, noise (DM z +1.58) |
| class_prior | direction/ece_pos | 0.0144 vs 0.0260 (+0.0116): beats, noise (boot z +1.92) | 0.0227 vs 0.0322 (+0.0095): beats (boot z +2.16) | 0.0193 vs 0.0332 (+0.0139): beats, noise (boot z +1.93) |
| class_prior | direction/acc | 0.4953 vs 0.4856 (+0.0097): beats, noise (DM z +0.74) | 0.5025 vs 0.4794 (+0.0231): beats, noise (DM z +1.44) | 0.5006 vs 0.4808 (+0.0198): beats, noise (DM z +1.30) |
| class_prior | direction/bal_acc | 0.4992 vs 0.5000 (-0.0008): does not beat, noise (boot z -0.08) | 0.5060 vs 0.5000 (+0.0060): beats, noise (boot z +0.62) | 0.5059 vs 0.5000 (+0.0059): beats, noise (boot z +0.62) |
| zero_delta | delta/rmse | 43.32 vs 43.32 (+0.00, +0.00%): does not beat | 54.31 vs 54.31 (+0.00, +0.00%): does not beat | 63.40 vs 63.40 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 26.28 vs 26.28 (+0.00, +0.00%): does not beat | 31.98 vs 31.98 (+0.00, +0.00%): does not beat | 36.80 vs 36.80 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 43.32 vs 43.34 (+0.01, +0.03%): beats, noise (DM z +1.44) | 54.31 vs 54.33 (+0.02, +0.04%): beats, noise (DM z +1.41) | 63.40 vs 63.43 (+0.03, +0.05%): beats, noise (DM z +1.40) |
| mean_delta | delta/mae | 26.28 vs 26.29 (+0.02, +0.07%): beats (DM z +2.85) | 31.98 vs 32.01 (+0.02, +0.08%): beats (DM z +2.13) | 36.80 vs 36.83 (+0.03, +0.08%): beats, noise (DM z +1.71) |
| const_var | variance/crps | 19.86 vs 20.56 (+0.69, +3.37%): beats (DM z +8.64) | 24.29 vs 25.09 (+0.80, +3.17%): beats (DM z +6.67) | 28.04 vs 28.85 (+0.81, +2.80%): beats (DM z +5.58) |
| const_var | variance/nll | 5.2873 vs 6.2346 (+0.9473): beats (DM z +4.34) | 5.5420 vs 6.5179 (+0.9759): beats (DM z +3.70) | 5.8411 vs 6.6968 (+0.8557): beats (DM z +3.77) |
| const_var | variance/pit_ks | 0.0273 vs 0.0828 (+0.0555): beats (boot z +7.03) | 0.0346 vs 0.0747 (+0.0401): beats (boot z +3.28) | 0.0317 vs 0.0725 (+0.0408): beats (boot z +3.64) |
| const_var | variance/corr_var_err2_spearman | 0.2971 vs 0.0000 (+0.2971): beats (boot z +10.46) | 0.2982 vs 0.0000 (+0.2982): beats (boot z +10.02) | 0.2792 vs 0.0000 (+0.2792): beats (boot z +8.50) |

## Backtest (costs included)

- n_trades: 687
- total_return: 0.0269
- sharpe_net: 3.4819
- sharpe_gross: 3.4819
- sortino: 5.2725
- max_drawdown: 0.0364
- hit_rate: 0.5124
- hit_rate_gross: 0.5124
- profit_factor: 1.0713
- avg_hold_bars: 8.1790
- exposure: 0.3784
- turnover: 1375.4061
- fees_paid: 0.0000
- traded_notional: 13754473.0289
- breakeven_cost_bps: 0.3908
- gross_edge_per_trade_bps: 0.4020
- costs_paid: 0.0000
- gross_pnl: 268.7720
- net_pnl: 268.7720

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 281.8334, indicator 1303.5973 (clip 20).
Clipped steps over the run: main 51.0000, indicator 104.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 49.0020 / 90.4203 | 2.0000 / 2.0000 | 2.8% / 2.8% | 0.0000 | 3512.0000 / 4092.0000 / 4440.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 13.2772 / 38.0976 | 0.0000 / 1.0000 | 0.0% / 1.4% | 0.0000 | 3452.0000 / 4067.0000 / 4454.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 30.6880 / 167.1062 | 2.0000 / 4.0000 | 2.8% / 5.6% | 0.0000 | 3414.0000 / 4008.0000 / 4421.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.5269 / 33.8067 | 0.0000 / 2.0000 | 0.0% / 2.8% | 0.0000 | 3493.0000 / 4116.0000 / 4488.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 281.7282 / 1303.5973 | 3.0000 / 6.0000 | 4.2% / 8.3% | 0.0000 | 3444.0000 / 4007.0000 / 4375.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 281.8334 / 527.4489 | 4.0000 / 9.0000 | 5.6% / 12.5% | 0.0000 | 3468.0000 / 4051.0000 / 4457.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 145.0068 / 406.9077 | 3.0000 / 9.0000 | 4.2% / 12.5% | 0.0000 | 3459.0000 / 4101.0000 / 4492.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.5473 / 85.8922 | 5.0000 / 15.0000 | 6.9% / 20.8% | 0.0000 | 3495.0000 / 4140.0000 / 4527.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 47.1185 / 321.4847 | 5.0000 / 16.0000 | 6.9% / 22.2% | 0.0000 | 3460.0000 / 4074.0000 / 4440.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 94.5313 / 388.0983 | 4.0000 / 21.0000 | 5.6% / 29.2% | 0.0000 | 3503.0000 / 4005.0000 / 4505.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 80.9796 / 209.6830 | 23.0000 / 19.0000 | 31.9% / 26.4% | 0.0000 | 3507.0000 / 4058.0000 / 4513.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.261 (corr skip/tower=-0.850), h1=0.351 (corr skip/tower=-0.269), h2=0.741 (corr skip/tower=-0.634).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -92 (TimeSeriesSplit fold 9, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-02-23T08:46:00 .. 2023-03-05T16:16:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.845, long_above 0.5132, short_below 0.4916, median 0.5013. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.69% | +3.48 | +3.64% | 687 |
| buy and hold | -8.52% | -7.39 | +9.73% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.93% .. +7.31%) | -0.03% | -0.04 | | |

The random null enters at the strategy's rate (0.0744 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 77% of its seeds on net return, 76% on net Sharpe and 77% on gross return.
