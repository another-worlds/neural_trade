# Evaluation report - dev split - run `20261201T210234Z-006d0d20-1e78a0fd-hygiene__f-8__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.2912 | 0.2960 | 0.1922 |
| accuracy | 0.5419 | 0.5397 | 0.5262 |
| balanced accuracy | 0.5371 | 0.5355 | 0.5214 |
| precision (up) | 0.5520 | 0.5498 | 0.5479 |
| recall / sensitivity (up) | 0.3292 | 0.3323 | 0.2139 |
| specificity (down) | 0.7450 | 0.7388 | 0.8289 |
| F1 (up) | 0.4124 | 0.4142 | 0.3077 |
| MCC | 0.0816 | 0.0778 | 0.0543 |
| AUC | 0.5564 | 0.5547 | 0.5578 |
| Brier | 0.2481 | 0.2479 | 0.2483 |
| ECE (positive class) | 0.0194 | 0.0135 | 0.0157 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 1636 / 1328 / 3879 / 3334 | 1793 / 1468 / 4152 / 3603 | 1218 / 1005 / 4868 / 4476 |
| Gaussian readout: calls up | 0.3530 | 0.3450 | 0.4211 |
| Gaussian readout: MCC | 0.0773 | 0.0854 | 0.0883 |
| Gaussian readout: AUC | 0.5526 | 0.5566 | 0.5552 |
| Gaussian readout: Brier | 0.2487 | 0.2485 | 0.2488 |
| Gaussian readout: ECE | 0.0268 | 0.0270 | 0.0324 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 147.11 | 178.86 | 203.48 |
| RMSE ($), raw heads | 149.72 | 183.88 | 210.40 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 90.94 | 111.54 | 128.76 |
| MAE ($), raw heads | 91.81 | 114.09 | 132.72 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0034 | -0.0028 | -0.0020 |
| skill vs zero, raw heads | -0.0393 | -0.0598 | -0.0714 |
| EV, served | -0.0035 | -0.0029 | -0.0021 |
| EV, raw heads | -0.0391 | -0.0595 | -0.0716 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0325 | -0.0181 | -0.0142 |
| corr, Spearman, raw heads | 0.0556 | 0.0698 | 0.0636 |
| mean predicted ($), served | -0.90 | -1.18 | -0.59 |
| mean predicted ($), raw heads | -4.32 | -6.81 | -4.37 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.3245 | 0.3247 | 0.4051 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.2076 | 0.1729 | 0.1345 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.31 | 84.02 | 97.22 |
| CRPSS vs constant variance | 0.1127 | 0.1079 | 0.1011 |
| NLL | 6.3374 | 6.5683 | 6.7030 |
| PIT KS | 0.0644 | 0.0504 | 0.0612 |
| var / err^2 Spearman | 0.3261 | 0.3038 | 0.2940 |
| coverage of the 90% interval | 0.8987 | 0.8961 | 0.8976 |
| width of the 90% interval ($) | 398.64 | 492.65 | 570.87 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0389 | [0.0065, 0.0698] | WORKS |
| h1 | 0.0445 | [0.0130, 0.0787] | WORKS |
| h2 | 0.0575 | [0.0186, 0.1013] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.208 / h1 0.173 / h2 0.134) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8026 | 0.7338 | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6354 | 0.4452 | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.4759 | 0.2599 | 0.3030 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8099 | 0.8220 | 0.7290 | 0.6257 |
| expected if the two signs were independent | 0.5852 | 0.5800 | 0.5618 | 0.4208 |

- P(up) unanimity (all three horizons call the same side): 0.8570

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0816 vs 0.0858 (-0.0042): does not beat, noise (boot z -0.27) | 0.0778 vs 0.0813 (-0.0034): does not beat, noise (boot z -0.25) | 0.0543 vs 0.0696 (-0.0153): does not beat, noise (boot z -1.00) |
| logreg_lags | direction/auc | 0.5564 vs 0.5660 (-0.0096): does not beat, noise (boot z -1.30) | 0.5547 vs 0.5574 (-0.0026): does not beat, noise (boot z -0.34) | 0.5578 vs 0.5612 (-0.0034): does not beat, noise (boot z -0.43) |
| logreg_lags | direction/brier | 0.2481 vs 0.2481 (+0.0000): beats, noise (DM z +0.12) | 0.2479 vs 0.2481 (+0.0002): beats, noise (DM z +0.50) | 0.2483 vs 0.2483 (-0.0000): does not beat, noise (DM z -0.02) |
| logreg_lags | direction/ece_pos | 0.0194 vs 0.0234 (+0.0040): beats, noise (boot z +0.59) | 0.0135 vs 0.0198 (+0.0063): beats, noise (boot z +1.05) | 0.0157 vs 0.0159 (+0.0002): beats, noise (boot z +0.01) |
| logreg_lags | direction/acc | 0.5419 vs 0.5401 (+0.0018): beats, noise (DM z +0.25) | 0.5397 vs 0.5389 (+0.0007): beats, noise (DM z +0.11) | 0.5262 vs 0.5330 (-0.0068): does not beat, noise (DM z -1.20) |
| logreg_lags | direction/bal_acc | 0.5371 vs 0.5326 (+0.0045): beats, noise (boot z +0.63) | 0.5355 vs 0.5330 (+0.0025): beats, noise (boot z +0.39) | 0.5214 vs 0.5286 (-0.0072): does not beat, noise (boot z -1.17) |
| class_prior | direction/mcc | 0.0816 vs 0.0000 (+0.0816): beats (boot z +3.56) | 0.0778 vs 0.0000 (+0.0778): beats (boot z +3.23) | 0.0543 vs 0.0000 (+0.0543): beats (boot z +2.02) |
| class_prior | direction/auc | 0.5564 vs 0.5000 (+0.0564): beats (boot z +4.21) | 0.5547 vs 0.5000 (+0.0547): beats (boot z +3.91) | 0.5578 vs 0.5000 (+0.0578): beats (boot z +3.55) |
| class_prior | direction/brier | 0.2481 vs 0.2499 (+0.0018): beats (DM z +3.21) | 0.2479 vs 0.2499 (+0.0020): beats (DM z +2.85) | 0.2483 vs 0.2499 (+0.0017): beats (DM z +2.02) |
| class_prior | direction/ece_pos | 0.0194 vs 0.0013 (-0.0181): does not beat, noise (boot z -1.76) | 0.0135 vs 0.0006 (-0.0128): does not beat, noise (boot z -1.47) | 0.0157 vs 0.0003 (-0.0154): does not beat, noise (boot z -1.52) |
| class_prior | direction/acc | 0.5419 vs 0.5116 (+0.0303): beats (DM z +2.48) | 0.5397 vs 0.5102 (+0.0295): beats (DM z +2.20) | 0.5262 vs 0.5077 (+0.0184): beats, noise (DM z +1.57) |
| class_prior | direction/bal_acc | 0.5371 vs 0.5000 (+0.0371): beats (boot z +3.60) | 0.5355 vs 0.5000 (+0.0355): beats (boot z +3.25) | 0.5214 vs 0.5000 (+0.0214): beats (boot z +2.05) |
| zero_delta | delta/rmse | 147.11 vs 146.86 (-0.25, -0.17%): does not beat, noise (DM z -1.62) | 178.86 vs 178.61 (-0.25, -0.14%): does not beat, noise (DM z -1.08) | 203.48 vs 203.27 (-0.21, -0.10%): does not beat, noise (DM z -0.95) |
| zero_delta | delta/mae | 90.94 vs 91.11 (+0.17, +0.18%): beats, noise (DM z +1.78) | 111.54 vs 111.83 (+0.29, +0.26%): beats (DM z +1.96) | 128.76 vs 129.04 (+0.27, +0.21%): beats, noise (DM z +1.74) |
| mean_delta | delta/rmse | 147.11 vs 146.88 (-0.23, -0.15%): does not beat, noise (DM z -1.24) | 178.86 vs 178.66 (-0.21, -0.12%): does not beat, noise (DM z -0.72) | 203.48 vs 203.34 (-0.14, -0.07%): does not beat, noise (DM z -0.36) |
| mean_delta | delta/mae | 90.94 vs 91.16 (+0.22, +0.25%): beats, noise (DM z +1.89) | 111.54 vs 111.89 (+0.35, +0.31%): beats, noise (DM z +1.73) | 128.76 vs 129.17 (+0.40, +0.31%): beats, noise (DM z +1.38) |
| const_var | variance/crps | 68.31 vs 76.99 (+8.68, +11.27%): beats (DM z +19.79) | 84.02 vs 94.18 (+10.16, +10.79%): beats (DM z +15.36) | 97.22 vs 108.15 (+10.93, +10.11%): beats (DM z +12.78) |
| const_var | variance/nll | 6.3374 vs 6.4903 (+0.1530): beats (DM z +2.46) | 6.5683 vs 6.6867 (+0.1184): beats, noise (DM z +1.70) | 6.7030 vs 6.8194 (+0.1165): beats, noise (DM z +1.52) |
| const_var | variance/pit_ks | 0.0644 vs 0.1575 (+0.0931): beats (boot z +11.25) | 0.0504 vs 0.1581 (+0.1077): beats (boot z +12.64) | 0.0612 vs 0.1590 (+0.0978): beats (boot z +9.41) |
| const_var | variance/corr_var_err2_spearman | 0.3261 vs 0.0000 (+0.3261): beats (boot z +13.69) | 0.3038 vs 0.0000 (+0.3038): beats (boot z +11.72) | 0.2940 vs 0.0000 (+0.2940): beats (boot z +10.63) |

## Backtest (costs included)

- n_trades: 350
- total_return: -0.0268
- sharpe_net: -3.0162
- sharpe_gross: -3.0162
- sortino: -4.0064
- max_drawdown: 0.0764
- hit_rate: 0.5486
- hit_rate_gross: 0.5486
- profit_factor: 0.9220
- avg_hold_bars: 12.7343
- exposure: 0.3002
- turnover: 679.8706
- fees_paid: 0.0000
- traded_notional: 6798134.3263
- breakeven_cost_bps: -0.7899
- gross_edge_per_trade_bps: -0.7413
- costs_paid: 0.0000
- gross_pnl: -268.4843
- net_pnl: -268.4843

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 74.6429, indicator 195.9755 (clip 20).
Clipped steps over the run: main 7.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.7284 / 50.8817 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3361.0000 / 3656.0000 / 3830.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.0850 / 3.5269 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3359.0000 / 3661.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.1481 / 12.0594 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3384.0000 / 3669.0000 / 3823.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.1802 / 3.1905 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4038.0000 / 4392.0000 / 4567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.2244 / 17.0261 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3330.0000 / 3638.0000 / 3827.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.8383 / 27.4263 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3373.0000 / 3612.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.3585 / 66.7491 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3469.0000 / 3743.0000 / 3940.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 74.6429 / 195.9755 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3386.0000 / 3643.0000 / 3820.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 68.2097 / 132.9140 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3418.0000 / 3658.0000 / 3793.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.750 (corr skip/tower=-0.054), h1=0.808 (corr skip/tower=0.021), h2=0.697 (corr skip/tower=0.169).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5147, long_above 0.5282, short_below 0.4563, median 0.4881. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -2.68% | -3.02 | +7.64% | 350 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.70% .. +7.45%) | +0.87% | +1.15 | | |

The random null enters at the strategy's rate (0.0337 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 25% of its seeds on net return, 29% on net Sharpe and 25% on gross return.
