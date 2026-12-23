# Evaluation report - dev split - run `20261223T094431Z-4390d8f6-dirty-be459bdf-default_X35__f-4__s6-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8763 | 10009 | 10729 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 667 | 536 |
| true up-rate | 0.4306 | 0.3954 | 0.3757 |
| calls up (predicted up-rate) | 0.2091 | 0.1613 | 0.1228 |
| accuracy | 0.6315 | 0.6445 | 0.6503 |
| balanced accuracy | 0.5929 | 0.5771 | 0.5602 |
| precision (up) | 0.6485 | 0.6239 | 0.6059 |
| recall / sensitivity (up) | 0.3149 | 0.2544 | 0.1980 |
| specificity (down) | 0.8709 | 0.8997 | 0.9225 |
| F1 (up) | 0.4239 | 0.3615 | 0.2984 |
| MCC | 0.2263 | 0.2049 | 0.1778 |
| AUC | 0.6111 | 0.6092 | 0.5934 |
| AUC unmasked (every bar that moved, no deadband) | 0.5727 | 0.5801 | 0.5614 |
| Brier | 0.2337 | 0.2301 | 0.2286 |
| ECE (positive class) | 0.0575 | 0.0626 | 0.0581 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0694 | 0.1046 | 0.1243 |
| TP / FP / TN / FN | 1188 / 644 / 4346 / 2585 | 1007 / 607 / 5444 / 2951 | 798 / 519 / 6179 / 3233 |
| Gaussian readout: calls up | 0.2463 | 0.2696 | 0.3220 |
| Gaussian readout: MCC | 0.2390 | 0.1916 | 0.1598 |
| Gaussian readout: AUC | 0.6485 | 0.6342 | 0.6056 |
| Gaussian readout: Brier | 0.2376 | 0.2406 | 0.2457 |
| Gaussian readout: ECE | 0.0979 | 0.1039 | 0.1180 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 195.92 | 248.80 | 298.49 |
| RMSE ($), raw heads | 193.92 | 244.69 | 294.58 |
| RMSE ($), zero prediction | 200.29 | 253.60 | 301.31 |
| MAE ($), served | 130.16 | 166.26 | 201.58 |
| MAE ($), raw heads | 127.92 | 160.88 | 195.12 |
| MAE ($), zero prediction | 134.16 | 170.66 | 204.08 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0432 | 0.0375 | 0.0186 |
| skill vs zero, raw heads | 0.0626 | 0.0690 | 0.0442 |
| EV, served | 0.0426 | 0.0367 | 0.0180 |
| EV, raw heads | 0.0645 | 0.0734 | 0.0466 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.2543 | 0.2716 | 0.2294 |
| corr, Spearman, raw heads | 0.2253 | 0.2274 | 0.2061 |
| mean predicted ($), served | -6.49 | -6.97 | -3.90 |
| mean predicted ($), raw heads | -14.70 | -25.64 | -27.68 |
| mean realised ($) | -4.92 | -7.42 | -9.88 |
| share predicted up, raw heads | 0.2502 | 0.2775 | 0.3501 |
| share realised up | 0.4382 | 0.4062 | 0.3866 |
| shrink beta (served = beta x raw, fit on cal) | 0.4417 | 0.2717 | 0.1408 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 97.39 | 124.32 | 148.61 |
| CRPSS vs constant variance | 0.0805 | 0.0739 | 0.0696 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0654 | 0.0625 | 0.0597 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0616 | 0.0582 | 0.0546 |
| NLL | 6.5925 | 6.8322 | 7.0109 |
| PIT KS | 0.0921 | 0.1158 | 0.1279 |
| var / err^2 Spearman | 0.3568 | 0.3931 | 0.4060 |
| coverage of the 90% interval | 0.9038 | 0.9045 | 0.9021 |
| width of the 90% interval ($) | 604.08 | 774.40 | 922.18 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0606 | [0.0130, 0.1002] | WORKS |
| h1 | 0.0633 | [0.0085, 0.1153] | WORKS |
| h2 | 0.0329 | [-0.0307, 0.0849] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.442 / h1 0.272 / h2 0.141) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8494 | 0.5478 | 0.6276 |
| abs(d h1) <= abs(d h2) | 0.6060 | 0.1976 | 0.6170 |
| full chain h0 <= h1 <= h2 | 0.4842 | 0.0655 | 0.3565 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8016 | 0.7884 | 0.7220 | 0.6487 |
| expected if the two signs were independent | 0.6535 | 0.6530 | 0.6125 | 0.5203 |

- P(up) unanimity (all three horizons call the same side): 0.9292

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.2263 vs 0.2034 (+0.0229): beats, noise (boot z +1.63) | 0.2049 vs 0.2034 (+0.0015): beats, noise (boot z +0.08) | 0.1778 vs 0.1679 (+0.0099): beats, noise (boot z +0.47) |
| logreg_lags | direction/auc | 0.6111 vs 0.5769 (+0.0343): beats (boot z +5.47) | 0.6092 vs 0.5846 (+0.0246): beats (boot z +3.61) | 0.5934 vs 0.5803 (+0.0132): beats (boot z +1.99) |
| logreg_lags | direction/brier | 0.2337 vs 0.2399 (+0.0062): beats (DM z +7.60) | 0.2301 vs 0.2335 (+0.0034): beats (DM z +3.34) | 0.2286 vs 0.2295 (+0.0010): beats, noise (DM z +0.83) |
| logreg_lags | direction/ece_pos | 0.0575 vs 0.0756 (+0.0182): beats, noise (boot z +1.88) | 0.0626 vs 0.0674 (+0.0048): beats, noise (boot z +0.65) | 0.0581 vs 0.0552 (-0.0029): does not beat, noise (boot z -0.34) |
| logreg_lags | direction/acc | 0.6315 vs 0.6220 (+0.0095): beats, noise (DM z +1.80) | 0.6445 vs 0.6441 (+0.0004): beats, noise (DM z +0.07) | 0.6503 vs 0.6484 (+0.0019): beats, noise (DM z +0.28) |
| logreg_lags | direction/bal_acc | 0.5929 vs 0.5805 (+0.0125): beats (boot z +2.13) | 0.5771 vs 0.5677 (+0.0093): beats, noise (boot z +1.40) | 0.5602 vs 0.5448 (+0.0155): beats (boot z +2.04) |
| contrarian | direction/mcc | 0.2263 vs 0.1975 (+0.0287): beats, noise (boot z +1.52) | 0.2049 vs 0.1748 (+0.0301): beats, noise (boot z +1.48) | 0.1778 vs 0.1575 (+0.0203): beats, noise (boot z +0.84) |
| contrarian | direction/auc | 0.6111 vs 0.5626 (+0.0485): beats (boot z +4.14) | 0.6092 vs 0.5827 (+0.0265): beats (boot z +2.31) | 0.5934 vs 0.5786 (+0.0148): beats, noise (boot z +1.07) |
| contrarian | direction/brier | 0.2337 vs 0.2418 (+0.0081): beats (DM z +6.09) | 0.2301 vs 0.2339 (+0.0038): beats (DM z +2.90) | 0.2286 vs 0.2294 (+0.0008): beats, noise (DM z +0.53) |
| contrarian | direction/ece_pos | 0.0575 vs 0.0817 (+0.0242): beats (boot z +2.58) | 0.0626 vs 0.0539 (-0.0087): does not beat, noise (boot z -1.30) | 0.0581 vs 0.0478 (-0.0103): does not beat, noise (boot z -1.07) |
| contrarian | direction/acc | 0.6315 vs 0.6191 (+0.0124): beats, noise (DM z +1.65) | 0.6445 vs 0.6350 (+0.0095): beats, noise (DM z +1.33) | 0.6503 vs 0.6458 (+0.0045): beats, noise (DM z +0.61) |
| contrarian | direction/bal_acc | 0.5929 vs 0.5738 (+0.0191): beats (boot z +2.46) | 0.5771 vs 0.5555 (+0.0215): beats (boot z +2.85) | 0.5602 vs 0.5419 (+0.0184): beats (boot z +2.18) |
| class_prior | direction/mcc | 0.2263 vs 0.0000 (+0.2263): beats (boot z +8.46) | 0.2049 vs 0.0000 (+0.2049): beats (boot z +7.19) | 0.1778 vs 0.0000 (+0.1778): beats (boot z +5.59) |
| class_prior | direction/auc | 0.6111 vs 0.5000 (+0.1111): beats (boot z +6.71) | 0.6092 vs 0.5000 (+0.1092): beats (boot z +6.05) | 0.5934 vs 0.5000 (+0.0934): beats (boot z +4.69) |
| class_prior | direction/brier | 0.2337 vs 0.2456 (+0.0119): beats (DM z +5.25) | 0.2301 vs 0.2398 (+0.0097): beats (DM z +3.97) | 0.2286 vs 0.2351 (+0.0065): beats (DM z +2.59) |
| class_prior | direction/ece_pos | 0.0575 vs 0.0214 (-0.0360): does not beat, significantly worse (boot z -2.82) | 0.0626 vs 0.0275 (-0.0351): does not beat, significantly worse (boot z -3.11) | 0.0581 vs 0.0238 (-0.0343): does not beat, significantly worse (boot z -3.04) |
| class_prior | direction/acc | 0.6315 vs 0.5694 (+0.0621): beats (DM z +4.41) | 0.6445 vs 0.6046 (+0.0400): beats (DM z +3.09) | 0.6503 vs 0.6243 (+0.0260): beats (DM z +2.26) |
| class_prior | direction/bal_acc | 0.5929 vs 0.5000 (+0.0929): beats (boot z +7.48) | 0.5771 vs 0.5000 (+0.0771): beats (boot z +6.37) | 0.5602 vs 0.5000 (+0.0602): beats (boot z +4.90) |
| zero_delta | delta/rmse | 195.92 vs 200.29 (+4.37, +2.18%): beats (DM z +6.19) | 248.80 vs 253.60 (+4.80, +1.89%): beats (DM z +5.89) | 298.49 vs 301.31 (+2.82, +0.94%): beats (DM z +5.03) |
| zero_delta | delta/mae | 130.16 vs 134.16 (+4.00, +2.98%): beats (DM z +9.17) | 166.26 vs 170.66 (+4.41, +2.58%): beats (DM z +9.21) | 201.58 vs 204.08 (+2.50, +1.22%): beats (DM z +7.32) |
| mean_delta | delta/rmse | 195.92 vs 200.24 (+4.31, +2.15%): beats (DM z +6.03) | 248.80 vs 253.50 (+4.70, +1.85%): beats (DM z +5.50) | 298.49 vs 301.16 (+2.67, +0.89%): beats (DM z +4.23) |
| mean_delta | delta/mae | 130.16 vs 133.75 (+3.59, +2.69%): beats (DM z +8.39) | 166.26 vs 169.72 (+3.47, +2.04%): beats (DM z +7.44) | 201.58 vs 202.56 (+0.97, +0.48%): beats (DM z +2.70) |
| const_var | variance/crps | 97.39 vs 105.91 (+8.52, +8.05%): beats (DM z +16.40) | 124.32 vs 134.23 (+9.92, +7.39%): beats (DM z +15.18) | 148.61 vs 159.72 (+11.11, +6.96%): beats (DM z +12.31) |
| const_var | variance/nll | 6.5925 vs 6.7405 (+0.1481): beats (DM z +7.61) | 6.8322 vs 6.9754 (+0.1432): beats (DM z +8.89) | 7.0109 vs 7.1465 (+0.1356): beats (DM z +5.74) |
| const_var | variance/pit_ks | 0.0921 vs 0.1274 (+0.0353): beats (boot z +9.18) | 0.1158 vs 0.1376 (+0.0218): beats (boot z +6.85) | 0.1279 vs 0.1433 (+0.0154): beats (boot z +5.42) |
| const_var | variance/corr_var_err2_spearman | 0.3568 vs 0.0000 (+0.3568): beats (boot z +14.78) | 0.3931 vs 0.0000 (+0.3931): beats (boot z +15.67) | 0.4060 vs 0.0000 (+0.4060): beats (boot z +15.34) |
| rv_gauss | variance/crps | 97.39 vs 99.39 (+2.00, +2.01%): beats (DM z +3.97) | 124.32 vs 126.42 (+2.10, +1.66%): beats (DM z +2.83) | 148.61 vs 151.01 (+2.40, +1.59%): beats (DM z +2.46) |
| rv_gauss | variance/nll | 6.5925 vs 6.6913 (+0.0988): beats (DM z +2.68) | 6.8322 vs 6.9379 (+0.1056): beats (DM z +2.30) | 7.0109 vs 7.1436 (+0.1327): beats (DM z +2.53) |
| rv_gauss | variance/pit_ks | 0.0921 vs 0.0708 (-0.0213): does not beat, significantly worse (boot z -4.81) | 0.1158 vs 0.0994 (-0.0164): does not beat, significantly worse (boot z -3.47) | 0.1279 vs 0.1166 (-0.0113): does not beat, significantly worse (boot z -2.69) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3568 vs 0.3501 (+0.0068): beats, noise (boot z +0.58) | 0.3931 vs 0.3510 (+0.0421): beats (boot z +3.10) | 0.4060 vs 0.3595 (+0.0464): beats (boot z +2.90) |
| har | variance/crps | 97.39 vs 98.98 (+1.59, +1.61%): beats (DM z +3.38) | 124.32 vs 125.85 (+1.53, +1.22%): beats (DM z +2.29) | 148.61 vs 150.19 (+1.57, +1.05%): beats, noise (DM z +1.82) |
| har | variance/nll | 6.5925 vs 6.6185 (+0.0260): beats, noise (DM z +1.22) | 6.8322 vs 6.8554 (+0.0232): beats, noise (DM z +0.88) | 7.0109 vs 7.0379 (+0.0270): beats, noise (DM z +1.05) |
| har | variance/pit_ks | 0.0921 vs 0.0758 (-0.0164): does not beat, significantly worse (boot z -4.09) | 0.1158 vs 0.1026 (-0.0132): does not beat, significantly worse (boot z -3.14) | 0.1279 vs 0.1184 (-0.0095): does not beat, significantly worse (boot z -2.61) |
| har | variance/corr_var_err2_spearman | 0.3568 vs 0.3562 (+0.0006): beats, noise (boot z +0.06) | 0.3931 vs 0.3541 (+0.0390): beats (boot z +2.85) | 0.4060 vs 0.3656 (+0.0404): beats (boot z +2.45) |

## Backtest (costs included)

- n_trades: 251
- total_return: 0.1947
- sharpe_net: 32.8150
- sharpe_gross: 32.8150
- sortino: 50.8020
- max_drawdown: 0.0133
- hit_rate: 0.5936
- hit_rate_gross: 0.5936
- profit_factor: 2.2767
- avg_hold_bars: 13.5219
- exposure: 0.2285
- turnover: 552.2495
- fees_paid: 0.0000
- traded_notional: 5523706.7317
- breakeven_cost_bps: 7.0507
- gross_edge_per_trade_bps: 7.1171
- costs_paid: 0.0000
- gross_pnl: 1947.3076
- net_pnl: 1947.3076

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 179.2565, indicator 251.0577 (clip 20).
Clipped steps over the run: main 17.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.6529 / 5.8254 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3057.0000 / 3448.0000 / 3700.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 29.1273 / 27.0072 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3042.0000 / 3401.0000 / 3606.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9687 / 2.2842 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2983.0000 / 3477.0000 / 3735.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.4908 / 16.2763 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3617.0000 / 4121.0000 / 4364.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.6030 / 13.2589 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3062.0000 / 3412.0000 / 3671.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 179.2565 / 251.0577 | 6.0000 / 7.0000 | 14.0% / 16.3% | 0.0000 | 3002.0000 / 3420.0000 / 3629.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 35.9867 / 77.9032 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3164.0000 / 3581.0000 / 3824.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 37.7110 / 50.0778 | 8.0000 / 2.0000 | 18.6% / 4.7% | 0.0000 | 3065.0000 / 3404.0000 / 3704.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.565 (corr skip/tower=0.240), h1=0.626 (corr skip/tower=0.201), h2=0.803 (corr skip/tower=0.017).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7893, long_above 0.5369, short_below 0.3572, median 0.4076. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +19.47% | +32.82 | +1.33% | 251 |
| buy and hold | -5.19% | -5.71 | +6.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.35% .. +4.40%) | -0.06% | -0.20 | | |

The random null enters at the strategy's rate (0.0219 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
