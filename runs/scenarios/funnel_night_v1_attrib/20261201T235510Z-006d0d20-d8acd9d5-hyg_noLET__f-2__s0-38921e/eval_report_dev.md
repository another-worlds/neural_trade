# Evaluation report - dev split - run `20261201T235510Z-006d0d20-d8acd9d5-hyg_noLET__f-2__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4082 | 0.3674 | 0.3719 |
| accuracy | 0.5133 | 0.4975 | 0.4899 |
| balanced accuracy | 0.5149 | 0.5015 | 0.4938 |
| precision (up) | 0.5265 | 0.5173 | 0.5068 |
| recall / sensitivity (up) | 0.4228 | 0.3689 | 0.3658 |
| specificity (down) | 0.6069 | 0.6342 | 0.6217 |
| F1 (up) | 0.4690 | 0.4307 | 0.4249 |
| MCC | 0.0302 | 0.0032 | -0.0129 |
| AUC | 0.5214 | 0.5050 | 0.5048 |
| Brier | 0.2502 | 0.2513 | 0.2510 |
| ECE (positive class) | 0.0172 | 0.0259 | 0.0287 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 1919 / 1726 / 2665 / 2620 | 1865 / 1740 / 3017 / 3191 | 1939 / 1887 / 3101 / 3361 |
| Gaussian readout: calls up | 0.4850 | n/a (beta = 0: readout is the constant 0.5) | 0.3101 |
| Gaussian readout: MCC | 0.0164 | n/a (beta = 0: readout is the constant 0.5) | 0.0158 |
| Gaussian readout: AUC | 0.5179 | n/a (beta = 0: readout is the constant 0.5) | 0.5070 |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0083 | n/a (beta = 0: readout is the constant 0.5) | 0.0176 |
| Gaussian readout of the raw heads: calls up | 0.4850 | 0.3737 | 0.3101 |
| Gaussian readout of the raw heads: MCC | 0.0164 | -0.0162 | 0.0158 |
| Gaussian readout of the raw heads: AUC | 0.5179 | 0.4971 | 0.5070 |
| Gaussian readout of the raw heads: Brier | 0.2509 | 0.2552 | 0.2547 |
| Gaussian readout of the raw heads: ECE | 0.0312 | 0.0662 | 0.0512 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.22 | 156.48 | 181.61 |
| RMSE ($), raw heads | 128.69 | 157.62 | 182.98 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.63 | 98.60 | 114.18 |
| MAE ($), raw heads | 81.83 | 99.47 | 115.07 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | n/a (beta = 0: served delta is 0) | -0.0004 |
| skill vs zero, raw heads | -0.0074 | -0.0146 | -0.0155 |
| EV, served | -0.0001 | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | -0.0076 | -0.0096 | -0.0073 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0111 | 0.0096 | 0.0090 |
| corr, Spearman, raw heads | 0.0198 | -0.0050 | 0.0017 |
| mean predicted ($), served | 0.02 | 0.00 | -0.71 |
| mean predicted ($), raw heads | 0.25 | -5.36 | -8.47 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.4891 | 0.4175 | 0.3440 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0627 | 0.0000 | 0.0838 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.33 | 73.18 | 84.90 |
| CRPSS vs constant variance | 0.0340 | 0.0312 | 0.0309 |
| NLL | 6.1287 | 6.3420 | 6.5256 |
| PIT KS | 0.0223 | 0.0321 | 0.0398 |
| var / err^2 Spearman | 0.4073 | 0.3928 | 0.3956 |
| coverage of the 90% interval | 0.8973 | 0.8995 | 0.8970 |
| width of the 90% interval ($) | 358.85 | 439.25 | 508.34 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0096 | [-0.0298, 0.0494] | NOISE |
| h1 | 0.0065 | [-0.0361, 0.0501] | NOISE |
| h2 | 0.0271 | [-0.0115, 0.0704] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.063 / h1 0.000 / h2 0.084) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7143 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.5976 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.3941 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5487 | 0.6867 | 0.6536 | 0.3875 |
| expected if the two signs were independent | 0.5003 | 0.5105 | 0.5199 | 0.2829 |

- P(up) unanimity (all three horizons call the same side): 0.8264

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0302 vs 0.0716 (-0.0414): does not beat, significantly worse (boot z -2.85) | 0.0032 vs 0.0301 (-0.0269): does not beat, noise (boot z -1.61) | -0.0129 vs 0.0353 (-0.0481): does not beat, significantly worse (boot z -2.94) |
| logreg_lags | direction/auc | 0.5214 vs 0.5394 (-0.0180): does not beat, significantly worse (boot z -2.74) | 0.5050 vs 0.5258 (-0.0208): does not beat, significantly worse (boot z -2.45) | 0.5048 vs 0.5259 (-0.0211): does not beat, significantly worse (boot z -2.27) |
| logreg_lags | direction/brier | 0.2502 vs 0.2496 (-0.0006): does not beat, noise (DM z -1.95) | 0.2513 vs 0.2506 (-0.0007): does not beat, noise (DM z -1.62) | 0.2510 vs 0.2503 (-0.0007): does not beat, noise (DM z -1.56) |
| logreg_lags | direction/ece_pos | 0.0172 vs 0.0195 (+0.0022): beats, noise (boot z +0.23) | 0.0259 vs 0.0182 (-0.0078): does not beat, noise (boot z -0.98) | 0.0287 vs 0.0182 (-0.0105): does not beat, noise (boot z -0.94) |
| logreg_lags | direction/acc | 0.5133 vs 0.5352 (-0.0218): does not beat, significantly worse (DM z -3.13) | 0.4975 vs 0.5161 (-0.0185): does not beat, significantly worse (DM z -1.99) | 0.4899 vs 0.5183 (-0.0284): does not beat, significantly worse (DM z -2.89) |
| logreg_lags | direction/bal_acc | 0.5149 vs 0.5357 (-0.0209): does not beat, significantly worse (boot z -2.90) | 0.5015 vs 0.5150 (-0.0135): does not beat, noise (boot z -1.64) | 0.4938 vs 0.5176 (-0.0239): does not beat, significantly worse (boot z -2.98) |
| class_prior | direction/mcc | 0.0302 vs 0.0000 (+0.0302): beats, noise (boot z +1.29) | 0.0032 vs 0.0000 (+0.0032): beats, noise (boot z +0.11) | -0.0129 vs 0.0000 (-0.0129): does not beat, noise (boot z -0.43) |
| class_prior | direction/auc | 0.5214 vs 0.5000 (+0.0214): beats, noise (boot z +1.36) | 0.5050 vs 0.5000 (+0.0050): beats, noise (boot z +0.26) | 0.5048 vs 0.5000 (+0.0048): beats, noise (boot z +0.24) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.22) | 0.2513 vs 0.2500 (-0.0014): does not beat, noise (DM z -1.32) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.02) |
| class_prior | direction/ece_pos | 0.0172 vs 0.0100 (-0.0072): does not beat, noise (boot z -1.40) | 0.0259 vs 0.0146 (-0.0114): does not beat, noise (boot z -1.34) | 0.0287 vs 0.0152 (-0.0135): does not beat, noise (boot z -1.26) |
| class_prior | direction/acc | 0.5133 vs 0.4917 (+0.0216): beats, noise (DM z +1.40) | 0.4975 vs 0.5152 (-0.0177): does not beat, noise (DM z -0.75) | 0.4899 vs 0.4848 (+0.0051): beats, noise (DM z +0.27) |
| class_prior | direction/bal_acc | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.29) | 0.5015 vs 0.5000 (+0.0015): beats, noise (boot z +0.11) | 0.4938 vs 0.5000 (-0.0062): does not beat, noise (boot z -0.43) |
| zero_delta | delta/rmse | 128.22 vs 128.21 (-0.01, -0.01%): does not beat, noise (DM z -0.43) | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.61 vs 181.57 (-0.04, -0.02%): does not beat, noise (DM z -0.71) |
| zero_delta | delta/mae | 81.63 vs 81.64 (+0.01, +0.01%): beats, noise (DM z +0.88) | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.18 vs 114.19 (+0.01, +0.01%): beats, noise (DM z +0.26) |
| mean_delta | delta/rmse | 128.22 vs 128.19 (-0.03, -0.02%): does not beat, noise (DM z -1.50) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.61 vs 181.51 (-0.11, -0.06%): does not beat, noise (DM z -1.25) |
| mean_delta | delta/mae | 81.63 vs 81.63 (+0.00, +0.01%): beats, noise (DM z +0.32) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.18 vs 114.18 (+0.01, +0.00%): beats, noise (DM z +0.08) |
| const_var | variance/crps | 60.33 vs 62.45 (+2.12, +3.40%): beats (DM z +12.31) | 73.18 vs 75.54 (+2.36, +3.12%): beats (DM z +10.00) | 84.90 vs 87.60 (+2.71, +3.09%): beats (DM z +8.19) |
| const_var | variance/nll | 6.1287 vs 6.4307 (+0.3021): beats (DM z +5.35) | 6.3420 vs 6.6279 (+0.2860): beats (DM z +4.64) | 6.5256 vs 6.7843 (+0.2587): beats (DM z +4.28) |
| const_var | variance/pit_ks | 0.0223 vs 0.0348 (+0.0125): beats (boot z +2.47) | 0.0321 vs 0.0428 (+0.0107): beats (boot z +2.02) | 0.0398 vs 0.0450 (+0.0053): beats, noise (boot z +0.91) |
| const_var | variance/corr_var_err2_spearman | 0.4073 vs 0.0000 (+0.4073): beats (boot z +14.50) | 0.3928 vs 0.0000 (+0.3928): beats (boot z +13.19) | 0.3956 vs 0.0000 (+0.3956): beats (boot z +12.63) |

## Backtest (costs included)

- n_trades: 592
- total_return: -0.0527
- sharpe_net: -6.6984
- sharpe_gross: -6.6984
- sortino: -9.0505
- max_drawdown: 0.0713
- hit_rate: 0.5541
- hit_rate_gross: 0.5541
- profit_factor: 0.8782
- avg_hold_bars: 10.7416
- exposure: 0.4283
- turnover: 1154.4854
- fees_paid: 0.0000
- traded_notional: 11545054.8698
- breakeven_cost_bps: -0.9121
- gross_edge_per_trade_bps: -0.8948
- costs_paid: 0.0000
- gross_pnl: -526.5132
- net_pnl: -526.5132

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 367.3168, indicator 413.9196 (clip 20).
Clipped steps over the run: main 5.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.8301 / 59.7114 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8948 / 7.6516 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.1409 / 3.1541 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.4988 / 9.4449 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.6534 / 13.4476 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.0876 / 24.7270 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 367.3168 / 413.9196 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 43.4328 / 214.5394 | 3.0000 / 8.0000 | 7.0% / 18.6% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.889 (corr skip/tower=0.588), h1=0.800 (corr skip/tower=0.619), h2=0.863 (corr skip/tower=0.595).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.208, long_above 0.5173, short_below 0.4659, median 0.4959. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -5.27% | -6.70 | +7.13% | 592 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.83% .. +6.96%) | -0.42% | -0.62 | | |

The random null enters at the strategy's rate (0.0697 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 11% of its seeds on net return, 14% on net Sharpe and 11% on gross return.
