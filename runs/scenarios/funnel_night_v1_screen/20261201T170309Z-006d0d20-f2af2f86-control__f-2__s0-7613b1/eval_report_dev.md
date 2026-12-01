# Evaluation report - dev split - run `20261201T170309Z-006d0d20-f2af2f86-control__f-2__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.6506 | 0.6449 | 0.6912 |
| accuracy | 0.4884 | 0.4962 | 0.5065 |
| balanced accuracy | 0.4859 | 0.4918 | 0.5007 |
| precision (up) | 0.4974 | 0.5088 | 0.5157 |
| recall / sensitivity (up) | 0.6367 | 0.6369 | 0.6919 |
| specificity (down) | 0.3350 | 0.3466 | 0.3095 |
| F1 (up) | 0.5585 | 0.5657 | 0.5909 |
| MCC | -0.0297 | -0.0172 | 0.0015 |
| AUC | 0.4867 | 0.5003 | 0.5038 |
| Brier | 0.2500 | 0.2500 | 0.2499 |
| ECE (positive class) | 0.0119 | 0.0140 | 0.0137 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2890 / 2920 / 1471 / 1649 | 3220 / 3108 / 1649 / 1836 | 3667 / 3444 / 1544 / 1633 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7382 | 0.6883 | 0.6809 |
| Gaussian readout of the raw heads: MCC | -0.0207 | -0.0378 | -0.0212 |
| Gaussian readout of the raw heads: AUC | 0.4859 | 0.4842 | 0.4824 |
| Gaussian readout of the raw heads: Brier | 0.2665 | 0.2689 | 0.2758 |
| Gaussian readout of the raw heads: ECE | 0.1080 | 0.1203 | 0.1313 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.57 |
| RMSE ($), raw heads | 129.32 | 159.38 | 185.54 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.19 |
| MAE ($), raw heads | 82.85 | 101.56 | 118.13 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0174 | -0.0373 | -0.0442 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0190 | -0.0406 | -0.0486 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0097 | -0.0188 | -0.0171 |
| corr, Spearman, raw heads | 0.0014 | -0.0151 | -0.0022 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 8.71 | 9.45 | 11.56 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.7746 | 0.7103 | 0.7035 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.65 | 73.22 | 85.03 |
| CRPSS vs constant variance | 0.0288 | 0.0307 | 0.0293 |
| NLL | 6.2167 | 6.4132 | 6.6446 |
| PIT KS | 0.0357 | 0.0311 | 0.0395 |
| var / err^2 Spearman | 0.3784 | 0.3895 | 0.3868 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8968 |
| width of the 90% interval ($) | 358.84 | 439.25 | 508.52 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0058 | [-0.0282, 0.0375] | NOISE |
| h1 | 0.0144 | [-0.0190, 0.0515] | NOISE |
| h2 | -0.0071 | [-0.0397, 0.0262] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7400 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.7683 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.5529 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7491 | 0.8216 | 0.8275 | 0.6066 |
| expected if the two signs were independent | 0.5859 | 0.5784 | 0.5863 | 0.3786 |

- P(up) unanimity (all three horizons call the same side): 0.6758

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0297 vs 0.0716 (-0.1012): does not beat, significantly worse (boot z -3.10) | -0.0172 vs 0.0301 (-0.0473): does not beat, significantly worse (boot z -1.96) | 0.0015 vs 0.0353 (-0.0337): does not beat, noise (boot z -1.09) |
| logreg_lags | direction/auc | 0.4867 vs 0.5394 (-0.0528): does not beat, significantly worse (boot z -2.32) | 0.5003 vs 0.5258 (-0.0255): does not beat, noise (boot z -1.54) | 0.5038 vs 0.5259 (-0.0221): does not beat, noise (boot z -1.03) |
| logreg_lags | direction/brier | 0.2500 vs 0.2496 (-0.0004): does not beat, noise (DM z -0.40) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +0.57) | 0.2499 vs 0.2503 (+0.0004): beats, noise (DM z +0.33) |
| logreg_lags | direction/ece_pos | 0.0119 vs 0.0195 (+0.0076): beats, noise (boot z +0.66) | 0.0140 vs 0.0182 (+0.0042): beats, noise (boot z +0.63) | 0.0137 vs 0.0182 (+0.0045): beats, noise (boot z +0.70) |
| logreg_lags | direction/acc | 0.4884 vs 0.5352 (-0.0468): does not beat, significantly worse (DM z -3.00) | 0.4962 vs 0.5161 (-0.0199): does not beat, noise (DM z -1.71) | 0.5065 vs 0.5183 (-0.0118): does not beat, noise (DM z -0.80) |
| logreg_lags | direction/bal_acc | 0.4859 vs 0.5357 (-0.0499): does not beat, significantly worse (boot z -3.12) | 0.4918 vs 0.5150 (-0.0232): does not beat, noise (boot z -1.96) | 0.5007 vs 0.5176 (-0.0169): does not beat, noise (boot z -1.12) |
| class_prior | direction/mcc | -0.0297 vs 0.0000 (-0.0297): does not beat, noise (boot z -1.33) | -0.0172 vs 0.0000 (-0.0172): does not beat, noise (boot z -0.73) | 0.0015 vs 0.0000 (+0.0015): beats, noise (boot z +0.07) |
| class_prior | direction/auc | 0.4867 vs 0.5000 (-0.0133): does not beat, noise (boot z -0.92) | 0.5003 vs 0.5000 (+0.0003): beats, noise (boot z +0.02) | 0.5038 vs 0.5000 (+0.0038): beats, noise (boot z +0.26) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.76) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.14) | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.76) |
| class_prior | direction/ece_pos | 0.0119 vs 0.0100 (-0.0019): does not beat, noise (boot z -0.21) | 0.0140 vs 0.0146 (+0.0006): beats, noise (boot z +0.09) | 0.0137 vs 0.0152 (+0.0015): beats, noise (boot z +0.33) |
| class_prior | direction/acc | 0.4884 vs 0.4917 (-0.0034): does not beat, noise (DM z -0.17) | 0.4962 vs 0.5152 (-0.0191): does not beat, noise (DM z -1.16) | 0.5065 vs 0.4848 (+0.0217): beats, noise (DM z +0.83) |
| class_prior | direction/bal_acc | 0.4859 vs 0.5000 (-0.0141): does not beat, noise (boot z -1.33) | 0.4918 vs 0.5000 (-0.0082): does not beat, noise (boot z -0.73) | 0.5007 vs 0.5000 (+0.0007): beats, noise (boot z +0.07) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.57 vs 181.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.19 vs 114.19 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.57 vs 181.51 (-0.07, -0.04%): does not beat, noise (DM z -1.84) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.19 vs 114.18 (-0.01, -0.00%): does not beat, noise (DM z -0.19) |
| const_var | variance/crps | 60.65 vs 62.45 (+1.80, +2.88%): beats (DM z +8.47) | 73.22 vs 75.54 (+2.32, +3.07%): beats (DM z +8.89) | 85.03 vs 87.60 (+2.57, +2.93%): beats (DM z +7.14) |
| const_var | variance/nll | 6.2167 vs 6.4307 (+0.2140): beats (DM z +3.39) | 6.4132 vs 6.6279 (+0.2148): beats (DM z +3.65) | 6.6446 vs 6.7843 (+0.1397): beats, noise (DM z +1.77) |
| const_var | variance/pit_ks | 0.0357 vs 0.0348 (-0.0009): does not beat, noise (boot z -0.10) | 0.0311 vs 0.0428 (+0.0117): beats, noise (boot z +1.20) | 0.0395 vs 0.0450 (+0.0055): beats, noise (boot z +0.47) |
| const_var | variance/corr_var_err2_spearman | 0.3784 vs 0.0000 (+0.3784): beats (boot z +13.00) | 0.3895 vs 0.0000 (+0.3895): beats (boot z +12.99) | 0.3868 vs 0.0000 (+0.3868): beats (boot z +12.23) |

## Backtest (costs included)

- n_trades: 567
- total_return: 0.0105
- sharpe_net: 1.6076
- sharpe_gross: 1.6076
- sortino: 2.3007
- max_drawdown: 0.0814
- hit_rate: 0.5432
- hit_rate_gross: 0.5432
- profit_factor: 1.0319
- avg_hold_bars: 9.9277
- exposure: 0.3790
- turnover: 1100.6756
- fees_paid: 0.0000
- traded_notional: 11007735.4286
- breakeven_cost_bps: 0.1907
- gross_edge_per_trade_bps: 0.2002
- costs_paid: 0.0000
- gross_pnl: 104.9466
- net_pnl: 104.9466

## Training health

13 epoch(s). Pre-clip gradient norm maximum over the run: main 227.9465, indicator 725.9424 (clip 20).
Clipped steps over the run: main 106.0000, indicator 77.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.2831 / 18.6897 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.5267 / 11.7532 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.1011 / 7.2260 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 20.0350 / 60.4436 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.0578 / 50.1879 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 58.8629 / 157.9962 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 87.3795 / 163.1100 | 4.0000 / 10.0000 | 9.3% / 23.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 156.9336 / 97.5999 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 47.2323 / 384.5341 | 16.0000 / 9.0000 | 37.2% / 20.9% | 0.0000 | 3087.0000 / 3358.0000 / 3613.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 40.1963 / 96.6377 | 27.0000 / 8.0000 | 62.8% / 18.6% | 0.0000 | 3069.0000 / 3395.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 27.3098 / 78.8296 | 17.0000 / 12.0000 | 39.5% / 27.9% | 0.0000 | 3015.0000 / 3403.0000 / 3611.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 35.0343 / 82.3425 | 14.0000 / 12.0000 | 32.6% / 27.9% | 0.0000 | 3103.0000 / 3387.0000 / 3544.0000 | 0.0000 / 0.0000 / 0.0000 |
| 12 | 227.9465 / 725.9424 | 21.0000 / 10.0000 | 48.8% / 23.3% | 0.0000 | 3050.0000 / 3420.0000 / 3573.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.059 (corr skip/tower=-0.803), h1=0.098 (corr skip/tower=-0.302), h2=0.363 (corr skip/tower=-0.648).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9669, long_above 0.5057, short_below 0.4967, median 0.5019. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.05% | +1.61 | +8.14% | 567 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.07% .. +8.11%) | -0.44% | -0.71 | | |

The random null enters at the strategy's rate (0.0615 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 61% of its seeds on net return, 61% on net Sharpe and 61% on gross return.
