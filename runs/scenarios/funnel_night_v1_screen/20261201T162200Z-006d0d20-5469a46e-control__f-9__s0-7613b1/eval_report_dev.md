# Evaluation report - dev split - run `20261201T162200Z-006d0d20-5469a46e-control__f-9__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.5348 | 0.7180 | 0.6311 |
| accuracy | 0.4844 | 0.5124 | 0.5004 |
| balanced accuracy | 0.4836 | 0.5063 | 0.4977 |
| precision (up) | 0.4965 | 0.5184 | 0.5083 |
| recall / sensitivity (up) | 0.5187 | 0.7241 | 0.6289 |
| specificity (down) | 0.4484 | 0.2884 | 0.3665 |
| F1 (up) | 0.5074 | 0.6042 | 0.5622 |
| MCC | -0.0329 | 0.0139 | -0.0048 |
| AUC | 0.4788 | 0.5229 | 0.5002 |
| Brier | 0.2500 | 0.2498 | 0.2500 |
| ECE (positive class) | 0.0158 | 0.0112 | 0.0101 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3074 / 3117 / 2534 / 2852 | 4512 / 4192 / 1699 / 1719 | 4001 / 3870 / 2239 / 2361 |
| Gaussian readout: calls up | 0.6721 | 0.6679 | 0.7115 |
| Gaussian readout: MCC | -0.0055 | -0.0065 | 0.0161 |
| Gaussian readout: AUC | 0.4974 | 0.4979 | 0.5132 |
| Gaussian readout: Brier | 0.2500 | 0.2501 | 0.2499 |
| Gaussian readout: ECE | 0.0105 | 0.0130 | 0.0083 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.64 | 213.59 | 246.47 |
| RMSE ($), raw heads | 177.96 | 224.44 | 261.24 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.85 | 149.02 | 171.63 |
| MAE ($), raw heads | 124.04 | 153.85 | 178.32 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | -0.0019 | -0.0016 |
| skill vs zero, raw heads | -0.0269 | -0.1063 | -0.1252 |
| EV, served | -0.0004 | -0.0019 | -0.0016 |
| EV, raw heads | -0.0261 | -0.1062 | -0.1246 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0149 | -0.0319 | -0.0174 |
| corr, Spearman, raw heads | 0.0027 | -0.0078 | 0.0199 |
| mean predicted ($), served | 0.31 | 0.17 | 0.49 |
| mean predicted ($), raw heads | 4.92 | 2.21 | 6.29 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.6697 | 0.6708 | 0.7104 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.0630 | 0.0761 | 0.0777 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.91 | 110.57 | 127.53 |
| CRPSS vs constant variance | 0.0158 | 0.0169 | 0.0168 |
| NLL | 6.5448 | 6.7417 | 6.8840 |
| PIT KS | 0.0361 | 0.0440 | 0.0426 |
| var / err^2 Spearman | 0.2648 | 0.2534 | 0.2442 |
| coverage of the 90% interval | 0.9127 | 0.9080 | 0.9116 |
| width of the 90% interval ($) | 563.38 | 688.59 | 800.92 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0042 | [-0.0277, 0.0360] | NOISE |
| h1 | 0.0325 | [0.0001, 0.0655] | WORKS |
| h2 | 0.0102 | [-0.0219, 0.0432] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.063 / h1 0.076 / h2 0.078) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7101 | 0.7850 | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7519 | 0.7608 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.4951 | 0.5670 | 0.2860 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6884 | 0.7468 | 0.7521 | 0.4509 |
| expected if the two signs were independent | 0.5104 | 0.5750 | 0.5543 | 0.2505 |

- P(up) unanimity (all three horizons call the same side): 0.4940

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0329 vs 0.0691 (-0.1021): does not beat, significantly worse (boot z -4.15) | 0.0139 vs 0.0496 (-0.0356): does not beat, noise (boot z -1.95) | -0.0048 vs 0.0527 (-0.0575): does not beat, significantly worse (boot z -2.50) |
| logreg_lags | direction/auc | 0.4788 vs 0.5537 (-0.0748): does not beat, significantly worse (boot z -4.57) | 0.5229 vs 0.5520 (-0.0291): does not beat, significantly worse (boot z -2.40) | 0.5002 vs 0.5501 (-0.0499): does not beat, significantly worse (boot z -3.08) |
| logreg_lags | direction/brier | 0.2500 vs 0.2483 (-0.0017): does not beat, significantly worse (DM z -3.30) | 0.2498 vs 0.2481 (-0.0017): does not beat, significantly worse (DM z -2.69) | 0.2500 vs 0.2480 (-0.0020): does not beat, significantly worse (DM z -2.33) |
| logreg_lags | direction/ece_pos | 0.0158 vs 0.0180 (+0.0023): beats, noise (boot z +0.24) | 0.0112 vs 0.0061 (-0.0052): does not beat, noise (boot z -0.58) | 0.0101 vs 0.0084 (-0.0017): does not beat, noise (boot z -0.14) |
| logreg_lags | direction/acc | 0.4844 vs 0.5365 (-0.0521): does not beat, significantly worse (DM z -4.23) | 0.5124 vs 0.5285 (-0.0161): does not beat, noise (DM z -1.94) | 0.5004 vs 0.5279 (-0.0276): does not beat, significantly worse (DM z -2.29) |
| logreg_lags | direction/bal_acc | 0.4836 vs 0.5332 (-0.0496): does not beat, significantly worse (boot z -4.11) | 0.5063 vs 0.5214 (-0.0152): does not beat, noise (boot z -1.86) | 0.4977 vs 0.5230 (-0.0253): does not beat, significantly worse (boot z -2.41) |
| class_prior | direction/mcc | -0.0329 vs 0.0000 (-0.0329): does not beat, noise (boot z -1.70) | 0.0139 vs 0.0000 (+0.0139): beats, noise (boot z +0.64) | -0.0048 vs 0.0000 (-0.0048): does not beat, noise (boot z -0.25) |
| class_prior | direction/auc | 0.4788 vs 0.5000 (-0.0212): does not beat, noise (boot z -1.65) | 0.5229 vs 0.5000 (+0.0229): beats, noise (boot z +1.65) | 0.5002 vs 0.5000 (+0.0002): beats, noise (boot z +0.02) |
| class_prior | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.88) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.10) | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.26) |
| class_prior | direction/ece_pos | 0.0158 vs 0.0064 (-0.0093): does not beat, noise (boot z -1.17) | 0.0112 vs 0.0027 (-0.0085): does not beat, noise (boot z -1.12) | 0.0101 vs 0.0020 (-0.0081): does not beat, noise (boot z -0.82) |
| class_prior | direction/acc | 0.4844 vs 0.5119 (-0.0275): does not beat, noise (DM z -1.96) | 0.5124 vs 0.5140 (-0.0016): does not beat, noise (DM z -0.13) | 0.5004 vs 0.5101 (-0.0098): does not beat, noise (DM z -0.66) |
| class_prior | direction/bal_acc | 0.4836 vs 0.5000 (-0.0164): does not beat, noise (boot z -1.70) | 0.5063 vs 0.5000 (+0.0063): beats, noise (boot z +0.64) | 0.4977 vs 0.5000 (-0.0023): does not beat, noise (boot z -0.25) |
| zero_delta | delta/rmse | 175.64 vs 175.61 (-0.03, -0.02%): does not beat, noise (DM z -0.60) | 213.59 vs 213.39 (-0.21, -0.10%): does not beat, noise (DM z -1.27) | 246.47 vs 246.28 (-0.20, -0.08%): does not beat, noise (DM z -0.84) |
| zero_delta | delta/mae | 122.85 vs 122.85 (+0.00, +0.00%): beats, noise (DM z +0.14) | 149.02 vs 148.95 (-0.07, -0.05%): does not beat, noise (DM z -0.78) | 171.63 vs 171.67 (+0.05, +0.03%): beats, noise (DM z +0.33) |
| mean_delta | delta/rmse | 175.64 vs 175.61 (-0.03, -0.02%): does not beat, noise (DM z -0.51) | 213.59 vs 213.39 (-0.20, -0.10%): does not beat, noise (DM z -1.21) | 246.47 vs 246.28 (-0.19, -0.08%): does not beat, noise (DM z -0.77) |
| mean_delta | delta/mae | 122.85 vs 122.87 (+0.02, +0.02%): beats, noise (DM z +0.55) | 149.02 vs 148.97 (-0.04, -0.03%): does not beat, noise (DM z -0.45) | 171.63 vs 171.71 (+0.08, +0.05%): beats, noise (DM z +0.54) |
| const_var | variance/crps | 90.91 vs 92.37 (+1.46, +1.58%): beats (DM z +4.29) | 110.57 vs 112.47 (+1.90, +1.69%): beats (DM z +4.01) | 127.53 vs 129.71 (+2.18, +1.68%): beats (DM z +3.47) |
| const_var | variance/nll | 6.5448 vs 6.5876 (+0.0428): beats (DM z +2.08) | 6.7417 vs 6.7821 (+0.0403): beats, noise (DM z +1.76) | 6.8840 vs 6.9254 (+0.0414): beats, noise (DM z +1.61) |
| const_var | variance/pit_ks | 0.0361 vs 0.0644 (+0.0283): beats (boot z +3.99) | 0.0440 vs 0.0740 (+0.0299): beats (boot z +3.60) | 0.0426 vs 0.0767 (+0.0341): beats (boot z +4.23) |
| const_var | variance/corr_var_err2_spearman | 0.2648 vs 0.0000 (+0.2648): beats (boot z +10.34) | 0.2534 vs 0.0000 (+0.2534): beats (boot z +9.03) | 0.2442 vs 0.0000 (+0.2442): beats (boot z +7.80) |

## Backtest (costs included)

- n_trades: 526
- total_return: -0.0316
- sharpe_net: -2.6287
- sharpe_gross: -2.6287
- sortino: -3.6006
- max_drawdown: 0.0729
- hit_rate: 0.5285
- hit_rate_gross: 0.5285
- profit_factor: 0.9440
- avg_hold_bars: 9.0380
- exposure: 0.3202
- turnover: 1057.3298
- fees_paid: 0.0000
- traded_notional: 10573256.9636
- breakeven_cost_bps: -0.5972
- gross_edge_per_trade_bps: -0.5693
- costs_paid: 0.0000
- gross_pnl: -315.7043
- net_pnl: -315.7043

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 210.6726, indicator 510.2415 (clip 20).
Clipped steps over the run: main 21.0000, indicator 47.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.2791 / 10.0870 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.1828 / 9.3145 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.8575 / 45.2713 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.5093 / 24.0460 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 131.0656 / 510.2415 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 101.5901 / 190.0303 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.7419 / 65.6524 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 58.0910 / 289.5645 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 56.9660 / 174.1128 | 3.0000 / 7.0000 | 7.0% / 16.3% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 23.2449 / 43.2806 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3341.0000 / 3623.0000 / 3837.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 210.6726 / 394.8527 | 6.0000 / 7.0000 | 14.0% / 16.3% | 0.0000 | 3311.0000 / 3642.0000 / 3834.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 30.5440 / 60.8130 | 4.0000 / 10.0000 | 9.3% / 23.3% | 0.0000 | 3320.0000 / 3583.0000 / 3795.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.663 (corr skip/tower=-0.875), h1=0.198 (corr skip/tower=0.047), h2=0.312 (corr skip/tower=-0.543).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6255, long_above 0.5103, short_below 0.4929, median 0.5022. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.16% | -2.63 | +7.29% | 526 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.68% .. +10.42%) | +0.73% | +0.76 | | |

The random null enters at the strategy's rate (0.0521 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 22% of its seeds on net return, 26% on net Sharpe and 22% on gross return.
