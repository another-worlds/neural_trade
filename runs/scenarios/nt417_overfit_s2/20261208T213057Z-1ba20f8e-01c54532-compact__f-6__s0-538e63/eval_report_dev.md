# Evaluation report - dev split - run `20261208T213057Z-1ba20f8e-01c54532-compact__f-6__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2865 | 0.2546 | 0.2406 |
| accuracy | 0.5212 | 0.5252 | 0.5210 |
| balanced accuracy | 0.5180 | 0.5235 | 0.5178 |
| precision (up) | 0.5239 | 0.5427 | 0.5309 |
| recall / sensitivity (up) | 0.3047 | 0.2783 | 0.2586 |
| specificity (down) | 0.7312 | 0.7687 | 0.7770 |
| F1 (up) | 0.3853 | 0.3679 | 0.3478 |
| MCC | 0.0398 | 0.0539 | 0.0417 |
| AUC | 0.5176 | 0.5177 | 0.5124 |
| AUC unmasked (every bar that moved, no deadband) | 0.5128 | 0.5138 | 0.5102 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0082 | 0.0128 | 0.0100 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1328 / 1207 / 3284 / 3030 | 1365 / 1150 / 3822 / 3540 | 1349 / 1192 / 4153 / 3867 |
| Gaussian readout: calls up | 0.3378 | 0.3085 | 0.2118 |
| Gaussian readout: MCC | 0.0535 | 0.0350 | 0.0520 |
| Gaussian readout: AUC | 0.5473 | 0.5198 | 0.5092 |
| Gaussian readout: Brier | 0.2492 | 0.2496 | 0.2497 |
| Gaussian readout: ECE | 0.0187 | 0.0066 | 0.0121 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.52 | 125.44 | 142.34 |
| RMSE ($), raw heads | 104.59 | 126.04 | 143.45 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.72 | 88.43 | 101.73 |
| MAE ($), raw heads | 72.71 | 88.80 | 102.63 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0018 | 0.0010 | 0.0008 |
| skill vs zero, raw heads | 0.0006 | -0.0086 | -0.0148 |
| EV, served | 0.0017 | 0.0005 | 0.0000 |
| EV, raw heads | 0.0003 | -0.0095 | -0.0159 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0429 | 0.0250 | 0.0214 |
| corr, Spearman, raw heads | 0.0595 | 0.0216 | 0.0023 |
| mean predicted ($), served | -0.27 | -1.09 | -2.00 |
| mean predicted ($), raw heads | -0.74 | -4.02 | -7.10 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.3015 | 0.2786 | 0.1893 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3631 | 0.2714 | 0.2824 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.35 | 66.54 | 76.38 |
| CRPSS vs constant variance | 0.1021 | 0.0921 | 0.0872 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 5.9988 | 6.2160 | 6.3608 |
| PIT KS | 0.0830 | 0.0961 | 0.0983 |
| var / err^2 Spearman | 0.3017 | 0.2939 | 0.2950 |
| coverage of the 90% interval | 0.8997 | 0.9016 | 0.9060 |
| width of the 90% interval ($) | 326.02 | 402.17 | 464.49 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0027 | [-0.0481, 0.0485] | NOISE |
| h1 | -0.0077 | [-0.0643, 0.0429] | NOISE |
| h2 | -0.0145 | [-0.0695, 0.0400] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.363 / h1 0.271 / h2 0.282) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8170 | 0.7320 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7220 | 0.7498 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.5637 | 0.5268 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8272 | 0.8475 | 0.9043 | 0.7173 |
| expected if the two signs were independent | 0.6017 | 0.6215 | 0.6766 | 0.4867 |

- P(up) unanimity (all three horizons call the same side): 0.9427

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0398 vs 0.0439 (-0.0042): does not beat, noise (boot z -0.40) | 0.0539 vs 0.0607 (-0.0068): does not beat, noise (boot z -0.75) | 0.0417 vs 0.0425 (-0.0009): does not beat, noise (boot z -0.09) |
| logreg_lags | direction/auc | 0.5176 vs 0.5174 (+0.0002): beats, noise (boot z +0.08) | 0.5177 vs 0.5211 (-0.0034): does not beat, noise (boot z -1.28) | 0.5124 vs 0.5162 (-0.0037): does not beat, noise (boot z -1.11) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.39) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.58) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.80) |
| logreg_lags | direction/ece_pos | 0.0082 vs 0.0087 (+0.0005): beats, noise (boot z +0.05) | 0.0128 vs 0.0184 (+0.0056): beats, noise (boot z +0.49) | 0.0100 vs 0.0215 (+0.0115): beats, noise (boot z +0.77) |
| logreg_lags | direction/acc | 0.5212 vs 0.5223 (-0.0011): does not beat, noise (DM z -0.23) | 0.5252 vs 0.5269 (-0.0017): does not beat, noise (DM z -0.45) | 0.5210 vs 0.5205 (+0.0005): beats, noise (DM z +0.11) |
| logreg_lags | direction/bal_acc | 0.5180 vs 0.5180 (-0.0000): does not beat, noise (boot z -0.01) | 0.5235 vs 0.5250 (-0.0015): does not beat, noise (boot z -0.38) | 0.5178 vs 0.5167 (+0.0011): beats, noise (boot z +0.26) |
| contrarian | direction/mcc | 0.0398 vs 0.0393 (+0.0005): beats, noise (boot z +0.02) | 0.0539 vs 0.0507 (+0.0032): beats, noise (boot z +0.11) | 0.0417 vs 0.0357 (+0.0059): beats, noise (boot z +0.20) |
| contrarian | direction/auc | 0.5176 vs 0.5289 (-0.0113): does not beat, noise (boot z -0.76) | 0.5177 vs 0.5290 (-0.0113): does not beat, noise (boot z -0.72) | 0.5124 vs 0.5191 (-0.0066): does not beat, noise (boot z -0.41) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -0.98) | 0.2497 vs 0.2491 (-0.0006): does not beat, noise (DM z -1.28) | 0.2498 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.57) |
| contrarian | direction/ece_pos | 0.0082 vs 0.0101 (+0.0019): beats, noise (boot z +0.26) | 0.0128 vs 0.0128 (+0.0001): beats, noise (boot z +0.01) | 0.0100 vs 0.0056 (-0.0044): does not beat, noise (boot z -0.55) |
| contrarian | direction/acc | 0.5212 vs 0.5210 (+0.0002): beats, noise (DM z +0.02) | 0.5252 vs 0.5256 (-0.0004): does not beat, noise (DM z -0.03) | 0.5210 vs 0.5187 (+0.0023): beats, noise (DM z +0.16) |
| contrarian | direction/bal_acc | 0.5180 vs 0.5189 (-0.0009): does not beat, noise (boot z -0.08) | 0.5235 vs 0.5250 (-0.0015): does not beat, noise (boot z -0.11) | 0.5178 vs 0.5175 (+0.0003): beats, noise (boot z +0.02) |
| class_prior | direction/mcc | 0.0398 vs 0.0000 (+0.0398): beats, noise (boot z +1.63) | 0.0539 vs 0.0000 (+0.0539): beats, noise (boot z +1.95) | 0.0417 vs 0.0000 (+0.0417): beats, noise (boot z +1.39) |
| class_prior | direction/auc | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.16) | 0.5177 vs 0.5000 (+0.0177): beats, noise (boot z +1.02) | 0.5124 vs 0.5000 (+0.0124): beats, noise (boot z +0.65) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.14) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.76) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.46) |
| class_prior | direction/ece_pos | 0.0082 vs 0.0035 (-0.0048): does not beat, noise (boot z -0.75) | 0.0128 vs 0.0002 (-0.0126): does not beat, noise (boot z -1.50) | 0.0100 vs 0.0021 (-0.0079): does not beat, noise (boot z -1.00) |
| class_prior | direction/acc | 0.5212 vs 0.5075 (+0.0137): beats, noise (DM z +1.01) | 0.5252 vs 0.5034 (+0.0218): beats, noise (DM z +1.54) | 0.5210 vs 0.5061 (+0.0149): beats, noise (DM z +0.99) |
| class_prior | direction/bal_acc | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.65) | 0.5235 vs 0.5000 (+0.0235): beats (boot z +1.99) | 0.5178 vs 0.5000 (+0.0178): beats, noise (boot z +1.41) |
| zero_delta | delta/rmse | 104.52 vs 104.62 (+0.09, +0.09%): beats, noise (DM z +0.86) | 125.44 vs 125.50 (+0.06, +0.05%): beats, noise (DM z +0.38) | 142.34 vs 142.40 (+0.06, +0.04%): beats, noise (DM z +0.23) |
| zero_delta | delta/mae | 72.72 vs 72.82 (+0.10, +0.14%): beats, noise (DM z +1.70) | 88.43 vs 88.53 (+0.10, +0.11%): beats, noise (DM z +1.00) | 101.73 vs 101.73 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/rmse | 104.52 vs 104.64 (+0.12, +0.11%): beats, noise (DM z +1.08) | 125.44 vs 125.54 (+0.10, +0.08%): beats, noise (DM z +0.62) | 142.34 vs 142.47 (+0.12, +0.09%): beats, noise (DM z +0.47) |
| mean_delta | delta/mae | 72.72 vs 72.83 (+0.11, +0.15%): beats, noise (DM z +1.70) | 88.43 vs 88.54 (+0.11, +0.13%): beats, noise (DM z +1.02) | 101.73 vs 101.75 (+0.02, +0.02%): beats, noise (DM z +0.11) |
| const_var | variance/crps | 54.35 vs 60.52 (+6.18, +10.21%): beats (DM z +27.45) | 66.54 vs 73.28 (+6.75, +9.21%): beats (DM z +21.72) | 76.38 vs 83.67 (+7.30, +8.72%): beats (DM z +19.53) |
| const_var | variance/nll | 5.9988 vs 6.2182 (+0.2195): beats (DM z +21.57) | 6.2160 vs 6.4110 (+0.1950): beats (DM z +19.85) | 6.3608 vs 6.5428 (+0.1821): beats (DM z +18.28) |
| const_var | variance/pit_ks | 0.0830 vs 0.1580 (+0.0750): beats (boot z +21.67) | 0.0961 vs 0.1594 (+0.0633): beats (boot z +17.12) | 0.0983 vs 0.1590 (+0.0608): beats (boot z +17.47) |
| const_var | variance/corr_var_err2_spearman | 0.3017 vs 0.0000 (+0.3017): beats (boot z +12.59) | 0.2939 vs 0.0000 (+0.2939): beats (boot z +11.01) | 0.2950 vs 0.0000 (+0.2950): beats (boot z +10.21) |
| rv_gauss | variance/crps | 54.35 vs 53.56 (-0.79, -1.47%): does not beat, significantly worse (DM z -4.57) | 66.54 vs 64.99 (-1.54, -2.38%): does not beat, significantly worse (DM z -5.66) | 76.38 vs 74.54 (-1.84, -2.47%): does not beat, significantly worse (DM z -4.77) |
| rv_gauss | variance/nll | 5.9988 vs 6.0292 (+0.0305): beats, noise (DM z +1.35) | 6.2160 vs 6.2250 (+0.0091): beats, noise (DM z +0.34) | 6.3608 vs 6.3620 (+0.0012): beats, noise (DM z +0.04) |
| rv_gauss | variance/pit_ks | 0.0830 vs 0.0283 (-0.0547): does not beat, significantly worse (boot z -7.14) | 0.0961 vs 0.0281 (-0.0679): does not beat, significantly worse (boot z -7.88) | 0.0983 vs 0.0272 (-0.0710): does not beat, significantly worse (boot z -7.06) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3017 vs 0.2814 (+0.0202): beats (boot z +2.67) | 0.2939 vs 0.2695 (+0.0244): beats (boot z +2.63) | 0.2950 vs 0.2566 (+0.0384): beats (boot z +3.28) |
| har | variance/crps | 54.35 vs 53.30 (-1.05, -1.97%): does not beat, significantly worse (DM z -7.08) | 66.54 vs 64.58 (-1.95, -3.02%): does not beat, significantly worse (DM z -8.15) | 76.38 vs 73.98 (-2.39, -3.24%): does not beat, significantly worse (DM z -7.25) |
| har | variance/nll | 5.9988 vs 5.9896 (-0.0092): does not beat, noise (DM z -0.53) | 6.2160 vs 6.1769 (-0.0390): does not beat, significantly worse (DM z -2.00) | 6.3608 vs 6.3060 (-0.0548): does not beat, significantly worse (DM z -2.64) |
| har | variance/pit_ks | 0.0830 vs 0.0229 (-0.0601): does not beat, significantly worse (boot z -9.85) | 0.0961 vs 0.0220 (-0.0740): does not beat, significantly worse (boot z -13.39) | 0.0983 vs 0.0213 (-0.0770): does not beat, significantly worse (boot z -11.18) |
| har | variance/corr_var_err2_spearman | 0.3017 vs 0.3020 (-0.0003): does not beat, noise (boot z -0.04) | 0.2939 vs 0.2984 (-0.0044): does not beat, noise (boot z -0.48) | 0.2950 vs 0.2894 (+0.0056): beats, noise (boot z +0.49) |

## Backtest (costs included)

- n_trades: 281
- total_return: 0.0260
- sharpe_net: 4.3507
- sharpe_gross: 4.3507
- sortino: 6.1690
- max_drawdown: 0.0334
- hit_rate: 0.5445
- hit_rate_gross: 0.5445
- profit_factor: 1.1289
- avg_hold_bars: 14.0427
- exposure: 0.2658
- turnover: 570.5887
- fees_paid: 0.0000
- traded_notional: 5706159.2859
- breakeven_cost_bps: 0.9125
- gross_edge_per_trade_bps: 0.9374
- costs_paid: 0.0000
- gross_pnl: 260.3447
- net_pnl: 260.3447

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 42.2641, indicator 104.8521 (clip 20).
Clipped steps over the run: main 1.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 9.4940 / 6.0547 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.0625 / 0.8458 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0951 / 25.6396 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.4175 / 8.1357 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.1818 / 21.7357 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 6.1064 / 16.8858 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 42.2641 / 104.8521 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 12.6153 / 20.9188 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.941 (corr skip/tower=0.805), h1=0.917 (corr skip/tower=0.672), h2=0.966 (corr skip/tower=0.678).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5055, long_above 0.5096, short_below 0.4779, median 0.4895. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.60% | +4.35 | +3.34% | 281 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.77% .. +4.33%) | -0.27% | -0.59 | | |

The random null enters at the strategy's rate (0.0258 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 83% on net Sharpe and 89% on gross return.
