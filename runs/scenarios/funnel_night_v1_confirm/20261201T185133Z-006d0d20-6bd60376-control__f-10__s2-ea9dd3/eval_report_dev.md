# Evaluation report - dev split - run `20261201T185133Z-006d0d20-6bd60376-control__f-10__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.5630 | 0.3315 | 0.5331 |
| accuracy | 0.5146 | 0.5168 | 0.5061 |
| balanced accuracy | 0.5155 | 0.5144 | 0.5063 |
| precision (up) | 0.5069 | 0.5146 | 0.5027 |
| recall / sensitivity (up) | 0.5787 | 0.3461 | 0.5394 |
| specificity (down) | 0.4523 | 0.6827 | 0.4732 |
| F1 (up) | 0.5404 | 0.4139 | 0.5204 |
| MCC | 0.0312 | 0.0306 | 0.0126 |
| AUC | 0.5147 | 0.5292 | 0.5017 |
| Brier | 0.2516 | 0.2498 | 0.2516 |
| ECE (positive class) | 0.0189 | 0.0035 | 0.0220 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 2501 / 2433 / 2009 / 1821 | 1659 / 1565 / 3367 / 3134 | 2750 / 2721 / 2444 / 2348 |
| Gaussian readout: calls up | 0.2685 | 0.3937 | 0.3818 |
| Gaussian readout: MCC | 0.0281 | 0.0273 | 0.0220 |
| Gaussian readout: AUC | 0.5133 | 0.5188 | 0.5132 |
| Gaussian readout: Brier | 0.2500 | 0.2499 | 0.2501 |
| Gaussian readout: ECE | 0.0029 | 0.0041 | 0.0071 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.25 | 178.55 | 208.78 |
| RMSE ($), raw heads | 146.50 | 180.83 | 214.60 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.60 | 114.24 | 132.07 |
| MAE ($), raw heads | 93.95 | 116.39 | 138.08 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | -0.0004 | -0.0026 |
| skill vs zero, raw heads | -0.0172 | -0.0261 | -0.0593 |
| EV, served | -0.0004 | -0.0007 | -0.0030 |
| EV, raw heads | -0.0176 | -0.0272 | -0.0608 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0111 | 0.0078 | -0.0008 |
| corr, Spearman, raw heads | 0.0296 | 0.0250 | 0.0111 |
| mean predicted ($), served | -1.71 | -0.88 | -1.25 |
| mean predicted ($), raw heads | -7.26 | -4.35 | -5.65 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.2065 | 0.3400 | 0.3357 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.2351 | 0.2031 | 0.2210 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 70.14 | 86.88 | 101.09 |
| CRPSS vs constant variance | 0.1179 | 0.1117 | 0.1094 |
| NLL | 6.2535 | 6.4730 | 6.6249 |
| PIT KS | 0.0811 | 0.0903 | 0.1007 |
| var / err^2 Spearman | 0.3688 | 0.4035 | 0.4046 |
| coverage of the 90% interval | 0.9014 | 0.9034 | 0.9005 |
| width of the 90% interval ($) | 422.69 | 518.08 | 594.09 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0014 | [-0.0332, 0.0321] | NOISE |
| h1 | 0.0415 | [0.0066, 0.0794] | WORKS |
| h2 | -0.0071 | [-0.0394, 0.0247] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.235 / h1 0.203 / h2 0.221) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6505 | 0.5744 | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.8675 | 0.8897 | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.5649 | 0.5142 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4722 | 0.8087 | 0.4763 | 0.2104 |
| expected if the two signs were independent | 0.4412 | 0.5724 | 0.4749 | 0.1256 |

- P(up) unanimity (all three horizons call the same side): 0.2482

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0312 vs 0.0269 (+0.0043): beats, noise (boot z +0.16) | 0.0306 vs 0.0330 (-0.0024): does not beat, noise (boot z -0.10) | 0.0126 vs 0.0472 (-0.0346): does not beat, noise (boot z -0.99) |
| logreg_lags | direction/auc | 0.5147 vs 0.5109 (+0.0038): beats, noise (boot z +0.24) | 0.5292 vs 0.5167 (+0.0125): beats, noise (boot z +0.65) | 0.5017 vs 0.5366 (-0.0349): does not beat, significantly worse (boot z -2.01) |
| logreg_lags | direction/brier | 0.2516 vs 0.2499 (-0.0017): does not beat, noise (DM z -1.58) | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.24) | 0.2516 vs 0.2496 (-0.0020): does not beat, significantly worse (DM z -2.13) |
| logreg_lags | direction/ece_pos | 0.0189 vs 0.0054 (-0.0135): does not beat, noise (boot z -1.58) | 0.0035 vs 0.0102 (+0.0067): beats, noise (boot z +0.97) | 0.0220 vs 0.0146 (-0.0074): does not beat, noise (boot z -0.61) |
| logreg_lags | direction/acc | 0.5146 vs 0.5149 (-0.0003): does not beat, noise (DM z -0.02) | 0.5168 vs 0.5177 (-0.0009): does not beat, noise (DM z -0.08) | 0.5061 vs 0.5226 (-0.0165): does not beat, noise (DM z -0.89) |
| logreg_lags | direction/bal_acc | 0.5155 vs 0.5111 (+0.0044): beats, noise (boot z +0.34) | 0.5144 vs 0.5139 (+0.0005): beats, noise (boot z +0.05) | 0.5063 vs 0.5211 (-0.0148): does not beat, noise (boot z -0.90) |
| class_prior | direction/mcc | 0.0312 vs 0.0000 (+0.0312): beats, noise (boot z +1.38) | 0.0306 vs 0.0000 (+0.0306): beats, noise (boot z +1.21) | 0.0126 vs 0.0000 (+0.0126): beats, noise (boot z +0.54) |
| class_prior | direction/auc | 0.5147 vs 0.5000 (+0.0147): beats, noise (boot z +1.01) | 0.5292 vs 0.5000 (+0.0292): beats, noise (boot z +1.83) | 0.5017 vs 0.5000 (+0.0017): beats, noise (boot z +0.11) |
| class_prior | direction/brier | 0.2516 vs 0.2500 (-0.0016): does not beat, noise (DM z -1.50) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.33) | 0.2516 vs 0.2500 (-0.0016): does not beat, noise (DM z -1.70) |
| class_prior | direction/ece_pos | 0.0189 vs 0.0004 (-0.0186): does not beat, significantly worse (boot z -2.01) | 0.0035 vs 0.0015 (-0.0020): does not beat, noise (boot z -0.34) | 0.0220 vs 0.0002 (-0.0217): does not beat, significantly worse (boot z -1.97) |
| class_prior | direction/acc | 0.5146 vs 0.5068 (+0.0078): beats, noise (DM z +0.41) | 0.5168 vs 0.5071 (+0.0097): beats, noise (DM z +0.61) | 0.5061 vs 0.5033 (+0.0028): beats, noise (DM z +0.13) |
| class_prior | direction/bal_acc | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.38) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.22) | 0.5063 vs 0.5000 (+0.0063): beats, noise (boot z +0.54) |
| zero_delta | delta/rmse | 145.25 vs 145.26 (+0.01, +0.01%): beats, noise (DM z +0.08) | 178.55 vs 178.52 (-0.03, -0.02%): does not beat, noise (DM z -0.17) | 208.78 vs 208.51 (-0.27, -0.13%): does not beat, noise (DM z -0.74) |
| zero_delta | delta/mae | 92.60 vs 92.57 (-0.04, -0.04%): does not beat, noise (DM z -0.41) | 114.24 vs 114.19 (-0.05, -0.05%): does not beat, noise (DM z -0.40) | 132.07 vs 131.70 (-0.36, -0.28%): does not beat, noise (DM z -1.38) |
| mean_delta | delta/rmse | 145.25 vs 145.21 (-0.04, -0.03%): does not beat, noise (DM z -0.32) | 178.55 vs 178.42 (-0.13, -0.07%): does not beat, noise (DM z -0.57) | 208.78 vs 208.37 (-0.42, -0.20%): does not beat, noise (DM z -0.95) |
| mean_delta | delta/mae | 92.60 vs 92.59 (-0.01, -0.01%): does not beat, noise (DM z -0.15) | 114.24 vs 114.24 (-0.00, -0.00%): does not beat, noise (DM z -0.01) | 132.07 vs 131.85 (-0.22, -0.16%): does not beat, noise (DM z -0.76) |
| const_var | variance/crps | 70.14 vs 79.52 (+9.38, +11.79%): beats (DM z +23.85) | 86.88 vs 97.80 (+10.92, +11.17%): beats (DM z +19.62) | 101.09 vs 113.51 (+12.42, +10.94%): beats (DM z +15.71) |
| const_var | variance/nll | 6.2535 vs 6.4984 (+0.2449): beats (DM z +9.71) | 6.4730 vs 6.7001 (+0.2271): beats (DM z +8.86) | 6.6249 vs 6.8498 (+0.2248): beats (DM z +7.57) |
| const_var | variance/pit_ks | 0.0811 vs 0.1629 (+0.0818): beats (boot z +18.17) | 0.0903 vs 0.1616 (+0.0713): beats (boot z +13.01) | 0.1007 vs 0.1644 (+0.0637): beats (boot z +8.71) |
| const_var | variance/corr_var_err2_spearman | 0.3688 vs 0.0000 (+0.3688): beats (boot z +14.74) | 0.4035 vs 0.0000 (+0.4035): beats (boot z +15.63) | 0.4046 vs 0.0000 (+0.4046): beats (boot z +15.94) |

## Backtest (costs included)

- n_trades: 583
- total_return: -0.0182
- sharpe_net: -2.0414
- sharpe_gross: -2.0414
- sortino: -2.8393
- max_drawdown: 0.0719
- hit_rate: 0.5300
- hit_rate_gross: 0.5300
- profit_factor: 0.9548
- avg_hold_bars: 9.4683
- exposure: 0.3717
- turnover: 1164.1236
- fees_paid: 0.0000
- traded_notional: 11641042.2845
- breakeven_cost_bps: -0.3121
- gross_edge_per_trade_bps: -0.2957
- costs_paid: 0.0000
- gross_pnl: -181.6624
- net_pnl: -181.6624

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 232.4678, indicator 2071.6719 (clip 20).
Clipped steps over the run: main 38.0000, indicator 44.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.4679 / 93.0922 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3833.0000 / 4044.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.5896 / 25.6227 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3779.0000 / 4037.0000 / 4217.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 36.6157 / 191.7989 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3861.0000 / 4101.0000 / 4242.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 21.0980 / 104.8302 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4594.0000 / 4878.0000 / 4994.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 232.4678 / 2071.6719 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3835.0000 / 4046.0000 / 4218.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 34.2333 / 165.2241 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3798.0000 / 4065.0000 / 4165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 43.9281 / 170.0100 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3929.0000 / 4236.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 83.1179 / 172.0331 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3815.0000 / 4089.0000 / 4201.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 75.2133 / 92.5241 | 6.0000 / 9.0000 | 14.0% / 20.9% | 0.0000 | 3796.0000 / 4050.0000 / 4202.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 90.8444 / 372.9783 | 16.0000 / 12.0000 | 37.2% / 27.9% | 0.0000 | 3841.0000 / 4057.0000 / 4199.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.901 (corr skip/tower=-0.698), h1=1.019 (corr skip/tower=-0.735), h2=0.955 (corr skip/tower=-0.611).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3827, long_above 0.5237, short_below 0.4806, median 0.5017. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.82% | -2.04 | +7.19% | 583 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.66% .. +7.20%) | +0.84% | +1.25 | | |

The random null enters at the strategy's rate (0.0625 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 22% of its seeds on net return, 27% on net Sharpe and 22% on gross return.
