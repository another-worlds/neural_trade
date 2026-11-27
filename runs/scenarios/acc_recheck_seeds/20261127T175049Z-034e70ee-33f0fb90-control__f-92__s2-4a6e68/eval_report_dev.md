# Evaluation report - dev split - run `20261127T175049Z-034e70ee-33f0fb90-control__f-92__s2-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9392 | 10127 | 10722 |
| n_eff of the scored moves (n scored // bars ahead) | 939 | 675 | 536 |
| true up-rate | 0.4856 | 0.4794 | 0.4808 |
| calls up (predicted up-rate) | 0.7129 | 0.6557 | 0.4752 |
| accuracy | 0.4993 | 0.4983 | 0.5115 |
| balanced accuracy | 0.5054 | 0.5047 | 0.5105 |
| precision (up) | 0.4894 | 0.4830 | 0.4919 |
| recall / sensitivity (up) | 0.7185 | 0.6606 | 0.4861 |
| specificity (down) | 0.2923 | 0.3488 | 0.5349 |
| F1 (up) | 0.5822 | 0.5580 | 0.4890 |
| MCC | 0.0119 | 0.0099 | 0.0211 |
| AUC | 0.5099 | 0.5098 | 0.5173 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0145 | 0.0239 | 0.0192 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0206 | 0.0192 |
| TP / FP / TN / FN | 3277 / 3419 / 1412 / 1284 | 3207 / 3433 / 1839 / 1648 | 2506 / 2589 / 2978 / 2649 |
| Gaussian readout: calls up | 0.6572 | 0.9160 | 0.9058 |
| Gaussian readout: MCC | 0.0048 | 0.0335 | 0.0489 |
| Gaussian readout: AUC | 0.5064 | 0.5228 | 0.5231 |
| Gaussian readout: Brier | 0.2500 | 0.2500 | 0.2500 |
| Gaussian readout: ECE | 0.0171 | 0.0240 | 0.0213 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 43.33 | 54.32 | 63.41 |
| RMSE ($), raw heads | 43.39 | 54.50 | 63.88 |
| RMSE ($), zero prediction | 43.32 | 54.31 | 63.40 |
| MAE ($), served | 26.28 | 31.99 | 36.80 |
| MAE ($), raw heads | 26.31 | 32.18 | 37.17 |
| MAE ($), zero prediction | 26.28 | 31.98 | 36.80 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0005 | -0.0002 | -0.0003 |
| skill vs zero, raw heads | -0.0029 | -0.0071 | -0.0152 |
| EV, served | -0.0002 | 0.0001 | -0.0000 |
| EV, raw heads | -0.0020 | -0.0001 | -0.0042 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0090 | 0.0197 | -0.0035 |
| corr, Spearman, raw heads | 0.0041 | 0.0175 | 0.0194 |
| mean predicted ($), served | 0.14 | 0.23 | 0.19 |
| mean predicted ($), raw heads | 0.54 | 2.90 | 4.42 |
| mean realised ($) | -1.39 | -2.08 | -2.78 |
| share predicted up, raw heads | 0.6557 | 0.9190 | 0.8996 |
| share realised up | 0.4734 | 0.4754 | 0.4770 |
| shrink beta (served = beta x raw, fit on cal) | 0.2508 | 0.0803 | 0.0428 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 19.89 | 24.39 | 28.07 |
| CRPSS vs constant variance | 0.0326 | 0.0279 | 0.0271 |
| NLL | 5.2362 | 5.6437 | 5.6981 |
| PIT KS | 0.0454 | 0.0420 | 0.0529 |
| var / err^2 Spearman | 0.2820 | 0.2538 | 0.2906 |
| coverage of the 90% interval | 0.9026 | 0.8991 | 0.8970 |
| width of the 90% interval ($) | 120.26 | 145.23 | 166.77 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0034 | [-0.0264, 0.0367] | NOISE |
| h1 | -0.0011 | [-0.0246, 0.0289] | NOISE |
| h2 | 0.0177 | [-0.0074, 0.0422] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.251 / h1 0.080 / h2 0.043) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7848 | 0.3868 | 0.5983 |
| abs(d h1) <= abs(d h2) | 0.7542 | 0.2513 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.5880 | 0.0608 | 0.3054 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6903 | 0.6599 | 0.5006 | 0.1789 |
| expected if the two signs were independent | 0.5653 | 0.6232 | 0.4846 | 0.1346 |

- P(up) unanimity (all three horizons call the same side): 0.2222

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0119 vs 0.0646 (-0.0527): does not beat, significantly worse (boot z -2.44) | 0.0099 vs 0.0750 (-0.0651): does not beat, significantly worse (boot z -2.55) | 0.0211 vs 0.0755 (-0.0544): does not beat, significantly worse (boot z -2.35) |
| logreg_lags | direction/auc | 0.5099 vs 0.5596 (-0.0496): does not beat, significantly worse (boot z -3.32) | 0.5098 vs 0.5695 (-0.0598): does not beat, significantly worse (boot z -3.82) | 0.5173 vs 0.5730 (-0.0557): does not beat, significantly worse (boot z -3.74) |
| logreg_lags | direction/brier | 0.2500 vs 0.2488 (-0.0012): does not beat, noise (DM z -0.93) | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -0.64) | 0.2500 vs 0.2489 (-0.0011): does not beat, noise (DM z -0.59) |
| logreg_lags | direction/ece_pos | 0.0145 vs 0.0315 (+0.0170): beats (boot z +2.56) | 0.0239 vs 0.0409 (+0.0170): beats (boot z +3.76) | 0.0192 vs 0.0445 (+0.0253): beats (boot z +3.09) |
| logreg_lags | direction/acc | 0.4993 vs 0.5244 (-0.0251): does not beat, significantly worse (DM z -2.20) | 0.4983 vs 0.5260 (-0.0277): does not beat, significantly worse (DM z -2.25) | 0.5115 vs 0.5237 (-0.0122): does not beat, noise (DM z -0.86) |
| logreg_lags | direction/bal_acc | 0.5054 vs 0.5299 (-0.0245): does not beat, significantly worse (boot z -2.48) | 0.5047 vs 0.5344 (-0.0297): does not beat, significantly worse (boot z -2.51) | 0.5105 vs 0.5330 (-0.0225): does not beat, significantly worse (boot z -2.16) |
| class_prior | direction/mcc | 0.0119 vs 0.0000 (+0.0119): beats, noise (boot z +0.62) | 0.0099 vs 0.0000 (+0.0099): beats, noise (boot z +0.60) | 0.0211 vs 0.0000 (+0.0211): beats, noise (boot z +1.39) |
| class_prior | direction/auc | 0.5099 vs 0.5000 (+0.0099): beats, noise (boot z +0.79) | 0.5098 vs 0.5000 (+0.0098): beats, noise (boot z +0.85) | 0.5173 vs 0.5000 (+0.0173): beats, noise (boot z +1.86) |
| class_prior | direction/brier | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +1.59) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.55) | 0.2500 vs 0.2507 (+0.0007): beats, noise (DM z +1.57) |
| class_prior | direction/ece_pos | 0.0145 vs 0.0260 (+0.0116): beats, noise (boot z +1.81) | 0.0239 vs 0.0322 (+0.0084): beats (boot z +2.28) | 0.0192 vs 0.0332 (+0.0140): beats, noise (boot z +1.92) |
| class_prior | direction/acc | 0.4993 vs 0.4856 (+0.0136): beats, noise (DM z +1.16) | 0.4983 vs 0.4794 (+0.0189): beats, noise (DM z +1.46) | 0.5115 vs 0.4808 (+0.0307): beats, noise (DM z +1.59) |
| class_prior | direction/bal_acc | 0.5054 vs 0.5000 (+0.0054): beats, noise (boot z +0.62) | 0.5047 vs 0.5000 (+0.0047): beats, noise (boot z +0.59) | 0.5105 vs 0.5000 (+0.0105): beats, noise (boot z +1.39) |
| zero_delta | delta/rmse | 43.33 vs 43.32 (-0.01, -0.02%): does not beat, noise (DM z -1.25) | 54.32 vs 54.31 (-0.01, -0.01%): does not beat, noise (DM z -0.73) | 63.41 vs 63.40 (-0.01, -0.01%): does not beat, noise (DM z -1.14) |
| zero_delta | delta/mae | 26.28 vs 26.28 (-0.00, -0.01%): does not beat, noise (DM z -0.56) | 31.99 vs 31.98 (-0.01, -0.02%): does not beat, noise (DM z -1.04) | 36.80 vs 36.80 (-0.00, -0.01%): does not beat, noise (DM z -0.58) |
| mean_delta | delta/rmse | 43.33 vs 43.34 (+0.00, +0.00%): beats, noise (DM z +0.22) | 54.32 vs 54.33 (+0.02, +0.03%): beats, noise (DM z +1.64) | 63.41 vs 63.43 (+0.02, +0.04%): beats, noise (DM z +1.39) |
| mean_delta | delta/mae | 26.28 vs 26.29 (+0.01, +0.05%): beats, noise (DM z +1.87) | 31.99 vs 32.01 (+0.02, +0.06%): beats (DM z +2.40) | 36.80 vs 36.83 (+0.03, +0.07%): beats (DM z +1.98) |
| const_var | variance/crps | 19.89 vs 20.56 (+0.67, +3.26%): beats (DM z +8.16) | 24.39 vs 25.09 (+0.70, +2.79%): beats (DM z +6.88) | 28.07 vs 28.85 (+0.78, +2.71%): beats (DM z +5.67) |
| const_var | variance/nll | 5.2362 vs 6.2346 (+0.9984): beats (DM z +4.82) | 5.6437 vs 6.5179 (+0.8742): beats (DM z +4.45) | 5.6981 vs 6.6968 (+0.9987): beats (DM z +3.35) |
| const_var | variance/pit_ks | 0.0454 vs 0.0828 (+0.0374): beats (boot z +2.98) | 0.0420 vs 0.0747 (+0.0328): beats (boot z +2.38) | 0.0529 vs 0.0725 (+0.0197): beats, noise (boot z +1.23) |
| const_var | variance/corr_var_err2_spearman | 0.2820 vs 0.0000 (+0.2820): beats (boot z +10.17) | 0.2538 vs 0.0000 (+0.2538): beats (boot z +8.40) | 0.2906 vs 0.0000 (+0.2906): beats (boot z +9.89) |

## Backtest (costs included)

- n_trades: 810
- total_return: -0.0011
- sharpe_net: 0.0165
- sharpe_gross: 0.0165
- sortino: 0.0234
- max_drawdown: 0.0449
- hit_rate: 0.4531
- hit_rate_gross: 0.4531
- profit_factor: 0.9975
- avg_hold_bars: 5.8617
- exposure: 0.3197
- turnover: 1596.3745
- fees_paid: 0.0000
- traded_notional: 15963400.7527
- breakeven_cost_bps: -0.0133
- gross_edge_per_trade_bps: 0.0003
- costs_paid: 0.0000
- gross_pnl: -10.6182
- net_pnl: -10.6182

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 552.8118, indicator 1906.6875 (clip 20).
Clipped steps over the run: main 28.0000, indicator 49.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 43.7986 / 19.4954 | 1.0000 / 0.0000 | 1.4% / 0.0% | 0.0000 | 3415.0000 / 3999.0000 / 4460.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 40.1363 / 70.0324 | 1.0000 / 1.0000 | 1.4% / 1.4% | 0.0000 | 3513.0000 / 4116.0000 / 4511.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 15.5428 / 24.0601 | 0.0000 / 1.0000 | 0.0% / 1.4% | 0.0000 | 3483.0000 / 4043.0000 / 4451.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.7831 / 282.4294 | 0.0000 / 4.0000 | 0.0% / 5.6% | 0.0000 | 3385.0000 / 4004.0000 / 4407.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.5772 / 30.9607 | 0.0000 / 1.0000 | 0.0% / 1.4% | 0.0000 | 3408.0000 / 4040.0000 / 4448.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 60.7619 / 152.7619 | 4.0000 / 5.0000 | 5.6% / 6.9% | 0.0000 | 3491.0000 / 4116.0000 / 4493.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 117.3143 / 180.9235 | 2.0000 / 5.0000 | 2.8% / 6.9% | 0.0000 | 3479.0000 / 4126.0000 / 4490.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 552.8118 / 1906.6875 | 11.0000 / 16.0000 | 15.3% / 22.2% | 0.0000 | 3502.0000 / 4105.0000 / 4495.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 216.9227 / 286.9108 | 9.0000 / 16.0000 | 12.5% / 22.2% | 0.0000 | 3373.0000 / 4109.0000 / 4438.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.164 (corr skip/tower=-0.689), h1=1.211 (corr skip/tower=-0.715), h2=1.003 (corr skip/tower=-0.244).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -92 (TimeSeriesSplit fold 9, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-02-23T08:46:00 .. 2023-03-05T16:16:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 2.175, long_above 0.5106, short_below 0.4957, median 0.5013. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.11% | +0.02 | +4.49% | 810 |
| buy and hold | -8.52% | -7.39 | +9.73% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.10% .. +6.66%) | +0.22% | +0.34 | | |

The random null enters at the strategy's rate (0.0802 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 43% of its seeds on net return, 43% on net Sharpe and 43% on gross return.
