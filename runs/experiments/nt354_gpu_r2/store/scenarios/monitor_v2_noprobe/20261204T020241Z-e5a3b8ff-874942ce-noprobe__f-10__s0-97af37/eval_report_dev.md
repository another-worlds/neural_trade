# Evaluation report - dev split - run `20261204T020241Z-e5a3b8ff-874942ce-noprobe__f-10__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5847 | 0.6880 | 0.6481 |
| accuracy | 0.5196 | 0.5295 | 0.5378 |
| balanced accuracy | 0.5180 | 0.5251 | 0.5341 |
| precision (up) | 0.5246 | 0.5299 | 0.5388 |
| recall / sensitivity (up) | 0.6024 | 0.7125 | 0.6813 |
| specificity (down) | 0.4336 | 0.3378 | 0.3869 |
| F1 (up) | 0.5608 | 0.6078 | 0.6018 |
| MCC | 0.0366 | 0.0542 | 0.0714 |
| AUC | 0.5212 | 0.5292 | 0.5407 |
| AUC unmasked (every bar that moved, no deadband) | 0.5195 | 0.5204 | 0.5293 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0101 | 0.0190 | 0.0267 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2656 / 2407 / 1843 / 1753 | 3539 / 3139 / 1601 / 1428 | 3594 / 3076 / 1941 / 1681 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.7589 | 0.7578 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0406 | 0.0552 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5324 | 0.5235 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2496 | 0.2499 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0173 | 0.0282 |
| Gaussian readout of the raw heads: calls up | 0.7941 | 0.7589 | 0.7578 |
| Gaussian readout of the raw heads: MCC | 0.0313 | 0.0406 | 0.0552 |
| Gaussian readout of the raw heads: AUC | 0.5263 | 0.5324 | 0.5235 |
| Gaussian readout of the raw heads: Brier | 0.2538 | 0.2525 | 0.2565 |
| Gaussian readout of the raw heads: ECE | 0.0577 | 0.0490 | 0.0590 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.30 | 154.35 | 178.55 |
| RMSE ($), raw heads | 126.53 | 155.59 | 182.33 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.32 | 101.65 | 118.15 |
| MAE ($), raw heads | 84.49 | 103.87 | 123.54 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0010 | 0.0003 |
| skill vs zero, raw heads | -0.0197 | -0.0151 | -0.0425 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0006 | 0.0001 |
| EV, raw heads | -0.0113 | -0.0114 | -0.0311 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0281 | 0.0310 | 0.0105 |
| corr, Spearman, raw heads | 0.0247 | 0.0290 | 0.0206 |
| mean predicted ($), served | 0.00 | 1.24 | 0.54 |
| mean predicted ($), raw heads | 14.84 | 14.81 | 25.88 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8367 | 0.7919 | 0.7852 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0837 | 0.0210 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.30 | 76.49 | 89.82 |
| CRPSS vs constant variance | 0.1467 | 0.1437 | 0.1311 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1473 | 6.3412 | 6.5171 |
| PIT KS | 0.0991 | 0.0880 | 0.1058 |
| var / err^2 Spearman | 0.3490 | 0.3335 | 0.3340 |
| coverage of the 90% interval | 0.8914 | 0.8850 | 0.8777 |
| width of the 90% interval ($) | 345.92 | 419.17 | 477.11 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0095 | [-0.0253, 0.0434] | NOISE |
| h1 | -0.0099 | [-0.0502, 0.0225] | NOISE |
| h2 | 0.0067 | [-0.0381, 0.0458] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.084 / h2 0.021) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6373 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8071 | 0.0651 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.5164 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6631 | 0.7639 | 0.7601 | 0.5874 |
| expected if the two signs were independent | 0.5814 | 0.6271 | 0.5976 | 0.4598 |

- P(up) unanimity (all three horizons call the same side): 0.8123

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0366 vs 0.0008 (+0.0358): beats (boot z +2.30) | 0.0542 vs 0.0176 (+0.0366): beats, noise (boot z +1.55) | 0.0714 vs 0.0411 (+0.0303): beats, noise (boot z +1.20) |
| logreg_lags | direction/auc | 0.5212 vs 0.5127 (+0.0084): beats, noise (boot z +1.89) | 0.5292 vs 0.5147 (+0.0145): beats (boot z +2.08) | 0.5407 vs 0.5271 (+0.0137): beats, noise (boot z +1.47) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.97) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.14) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.03) |
| logreg_lags | direction/ece_pos | 0.0101 vs 0.0173 (+0.0072): beats, noise (boot z +0.65) | 0.0190 vs 0.0174 (-0.0017): does not beat, noise (boot z -0.16) | 0.0267 vs 0.0170 (-0.0097): does not beat, noise (boot z -0.85) |
| logreg_lags | direction/acc | 0.5196 vs 0.4986 (+0.0210): beats (DM z +2.26) | 0.5295 vs 0.5060 (+0.0235): beats, noise (DM z +1.61) | 0.5378 vs 0.5179 (+0.0199): beats, noise (DM z +1.37) |
| logreg_lags | direction/bal_acc | 0.5180 vs 0.5004 (+0.0177): beats (boot z +2.31) | 0.5251 vs 0.5086 (+0.0165): beats, noise (boot z +1.48) | 0.5341 vs 0.5202 (+0.0139): beats, noise (boot z +1.14) |
| contrarian | direction/mcc | 0.0366 vs 0.0009 (+0.0357): beats, noise (boot z +1.72) | 0.0542 vs 0.0099 (+0.0443): beats, noise (boot z +1.67) | 0.0714 vs 0.0239 (+0.0475): beats, noise (boot z +1.67) |
| contrarian | direction/auc | 0.5212 vs 0.5048 (+0.0164): beats, noise (boot z +1.91) | 0.5292 vs 0.5139 (+0.0152): beats, noise (boot z +1.68) | 0.5407 vs 0.5316 (+0.0092): beats, noise (boot z +0.85) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.44) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.35) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.57) |
| contrarian | direction/ece_pos | 0.0101 vs 0.0150 (+0.0048): beats, noise (boot z +0.47) | 0.0190 vs 0.0169 (-0.0022): does not beat, noise (boot z -0.20) | 0.0267 vs 0.0167 (-0.0100): does not beat, noise (boot z -0.80) |
| contrarian | direction/acc | 0.5196 vs 0.4976 (+0.0219): beats, noise (DM z +1.80) | 0.5295 vs 0.5015 (+0.0280): beats, noise (DM z +1.72) | 0.5378 vs 0.5075 (+0.0303): beats, noise (DM z +1.73) |
| contrarian | direction/bal_acc | 0.5180 vs 0.5004 (+0.0176): beats, noise (boot z +1.76) | 0.5251 vs 0.5048 (+0.0204): beats, noise (boot z +1.63) | 0.5341 vs 0.5114 (+0.0228): beats, noise (boot z +1.68) |
| class_prior | direction/mcc | 0.0366 vs 0.0000 (+0.0366): beats, noise (boot z +1.58) | 0.0542 vs 0.0000 (+0.0542): beats (boot z +2.25) | 0.0714 vs 0.0000 (+0.0714): beats (boot z +2.57) |
| class_prior | direction/auc | 0.5212 vs 0.5000 (+0.0212): beats, noise (boot z +1.49) | 0.5292 vs 0.5000 (+0.0292): beats, noise (boot z +1.92) | 0.5407 vs 0.5000 (+0.0407): beats (boot z +2.41) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.43) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.53) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.92) |
| class_prior | direction/ece_pos | 0.0101 vs 0.0131 (+0.0029): beats, noise (boot z +0.39) | 0.0190 vs 0.0150 (-0.0041): does not beat, noise (boot z -0.41) | 0.0267 vs 0.0157 (-0.0110): does not beat, noise (boot z -0.86) |
| class_prior | direction/acc | 0.5196 vs 0.4908 (+0.0288): beats, noise (DM z +1.42) | 0.5295 vs 0.4883 (+0.0412): beats, noise (DM z +1.61) | 0.5378 vs 0.4875 (+0.0503): beats, noise (DM z +1.88) |
| class_prior | direction/bal_acc | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.58) | 0.5251 vs 0.5000 (+0.0251): beats (boot z +2.27) | 0.5341 vs 0.5000 (+0.0341): beats (boot z +2.58) |
| zero_delta | delta/rmse | 125.30 vs 125.30 (+0.00, +0.00%): does not beat | 154.35 vs 154.43 (+0.08, +0.05%): beats, noise (DM z +1.39) | 178.55 vs 178.57 (+0.02, +0.01%): beats, noise (DM z +0.97) |
| zero_delta | delta/mae | 82.32 vs 82.32 (+0.00, +0.00%): does not beat | 101.65 vs 101.69 (+0.04, +0.04%): beats, noise (DM z +0.83) | 118.15 vs 118.17 (+0.02, +0.01%): beats, noise (DM z +0.73) |
| mean_delta | delta/rmse | 125.30 vs 125.37 (+0.07, +0.05%): beats, noise (DM z +1.33) | 154.35 vs 154.55 (+0.20, +0.13%): beats, noise (DM z +1.66) | 178.55 vs 178.76 (+0.21, +0.12%): beats, noise (DM z +1.43) |
| mean_delta | delta/mae | 82.32 vs 82.39 (+0.07, +0.08%): beats, noise (DM z +1.62) | 101.65 vs 101.77 (+0.12, +0.12%): beats, noise (DM z +1.08) | 118.15 vs 118.30 (+0.15, +0.13%): beats, noise (DM z +1.11) |
| const_var | variance/crps | 62.30 vs 73.01 (+10.71, +14.67%): beats (DM z +32.55) | 76.49 vs 89.33 (+12.83, +14.37%): beats (DM z +23.55) | 89.82 vs 103.37 (+13.55, +13.11%): beats (DM z +22.15) |
| const_var | variance/nll | 6.1473 vs 6.4391 (+0.2918): beats (DM z +15.94) | 6.3412 vs 6.6337 (+0.2925): beats (DM z +12.44) | 6.5171 vs 6.7746 (+0.2574): beats (DM z +12.92) |
| const_var | variance/pit_ks | 0.0991 vs 0.1872 (+0.0881): beats (boot z +23.42) | 0.0880 vs 0.1888 (+0.1008): beats (boot z +16.30) | 0.1058 vs 0.1889 (+0.0831): beats (boot z +20.50) |
| const_var | variance/corr_var_err2_spearman | 0.3490 vs 0.0000 (+0.3490): beats (boot z +12.91) | 0.3335 vs 0.0000 (+0.3335): beats (boot z +11.34) | 0.3340 vs 0.0000 (+0.3340): beats (boot z +10.99) |
| rv_gauss | variance/crps | 62.30 vs 60.31 (-1.99, -3.30%): does not beat, significantly worse (DM z -9.00) | 76.49 vs 74.73 (-1.77, -2.36%): does not beat, significantly worse (DM z -5.48) | 89.82 vs 87.11 (-2.71, -3.11%): does not beat, significantly worse (DM z -5.97) |
| rv_gauss | variance/nll | 6.1473 vs 6.1853 (+0.0380): beats, noise (DM z +0.96) | 6.3412 vs 6.4271 (+0.0859): beats, noise (DM z +1.87) | 6.5171 vs 6.5912 (+0.0740): beats, noise (DM z +1.39) |
| rv_gauss | variance/pit_ks | 0.0991 vs 0.0285 (-0.0706): does not beat, significantly worse (boot z -8.63) | 0.0880 vs 0.0362 (-0.0518): does not beat, significantly worse (boot z -5.13) | 0.1058 vs 0.0405 (-0.0652): does not beat, significantly worse (boot z -5.82) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3490 vs 0.3612 (-0.0122): does not beat, noise (boot z -1.51) | 0.3335 vs 0.3506 (-0.0171): does not beat, noise (boot z -1.80) | 0.3340 vs 0.3413 (-0.0073): does not beat, noise (boot z -0.79) |
| har | variance/crps | 62.30 vs 60.06 (-2.24, -3.74%): does not beat, significantly worse (DM z -10.22) | 76.49 vs 74.29 (-2.20, -2.96%): does not beat, significantly worse (DM z -6.98) | 89.82 vs 86.52 (-3.30, -3.81%): does not beat, significantly worse (DM z -7.83) |
| har | variance/nll | 6.1473 vs 6.1874 (+0.0401): beats, noise (DM z +0.77) | 6.3412 vs 6.3925 (+0.0513): beats, noise (DM z +1.01) | 6.5171 vs 6.5343 (+0.0172): beats, noise (DM z +0.32) |
| har | variance/pit_ks | 0.0991 vs 0.0277 (-0.0714): does not beat, significantly worse (boot z -8.66) | 0.0880 vs 0.0310 (-0.0570): does not beat, significantly worse (boot z -5.71) | 0.1058 vs 0.0331 (-0.0727): does not beat, significantly worse (boot z -6.59) |
| har | variance/corr_var_err2_spearman | 0.3490 vs 0.3674 (-0.0184): does not beat, significantly worse (boot z -2.67) | 0.3335 vs 0.3568 (-0.0233): does not beat, significantly worse (boot z -2.55) | 0.3340 vs 0.3464 (-0.0124): does not beat, noise (boot z -1.32) |

## Backtest (costs included)

- n_trades: 401
- total_return: 0.0094
- sharpe_net: 1.5757
- sharpe_gross: 1.5757
- sortino: 2.1821
- max_drawdown: 0.0318
- hit_rate: 0.6085
- hit_rate_gross: 0.6085
- profit_factor: 1.0344
- avg_hold_bars: 10.3217
- exposure: 0.2787
- turnover: 813.7401
- fees_paid: 0.0000
- traded_notional: 8137444.3286
- breakeven_cost_bps: 0.2298
- gross_edge_per_trade_bps: 0.2505
- costs_paid: 0.0000
- gross_pnl: 93.5193
- net_pnl: 93.5193

## Training health

4 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9597, indicator 55.5695 (clip 20).
Clipped steps over the run: main 1.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 55.5695 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 10.3350 / 28.3081 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2104 / 3.0084 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.7503 / 14.3347 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.422), h1=0.960 (corr skip/tower=0.267), h2=0.946 (corr skip/tower=0.394).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4781, long_above 0.5156, short_below 0.4827, median 0.5032. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.94% | +1.58 | +3.18% | 401 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.56% .. +3.94%) | +0.01% | +0.01 | | |

The random null enters at the strategy's rate (0.0374 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 60% of its seeds on net return, 57% on net Sharpe and 60% on gross return.
