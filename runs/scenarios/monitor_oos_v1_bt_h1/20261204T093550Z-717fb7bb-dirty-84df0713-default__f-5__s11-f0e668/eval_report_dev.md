# Evaluation report - dev split - run `20261204T093550Z-717fb7bb-dirty-84df0713-default__f-5__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10464 | 11339 | 11788 |
| n_eff of the scored moves (n scored // bars ahead) | 1046 | 755 | 589 |
| true up-rate | 0.5106 | 0.5127 | 0.5124 |
| calls up (predicted up-rate) | 0.4275 | 0.4214 | 0.4098 |
| accuracy | 0.5231 | 0.5179 | 0.5204 |
| balanced accuracy | 0.5247 | 0.5200 | 0.5227 |
| precision (up) | 0.5395 | 0.5364 | 0.5401 |
| recall / sensitivity (up) | 0.4516 | 0.4408 | 0.4320 |
| specificity (down) | 0.5977 | 0.5991 | 0.6134 |
| F1 (up) | 0.4916 | 0.4840 | 0.4800 |
| MCC | 0.0499 | 0.0404 | 0.0461 |
| AUC | 0.5327 | 0.5268 | 0.5281 |
| AUC unmasked (every bar that moved, no deadband) | 0.5280 | 0.5263 | 0.5327 |
| Brier | 0.2496 | 0.2498 | 0.2496 |
| ECE (positive class) | 0.0118 | 0.0146 | 0.0139 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0106 | 0.0127 | 0.0124 |
| TP / FP / TN / FN | 2413 / 2060 / 3061 / 2930 | 2563 / 2215 / 3310 / 3251 | 2609 / 2222 / 3526 / 3431 |
| Gaussian readout: calls up | 0.2339 | 0.3303 | 0.2699 |
| Gaussian readout: MCC | 0.0095 | -0.0020 | -0.0149 |
| Gaussian readout: AUC | 0.5129 | 0.4952 | 0.4999 |
| Gaussian readout: Brier | 0.2500 | 0.2501 | 0.2502 |
| Gaussian readout: ECE | 0.0143 | 0.0136 | 0.0172 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 126.09 | 152.45 | 176.30 |
| RMSE ($), raw heads | 127.24 | 154.72 | 180.49 |
| RMSE ($), zero prediction | 126.08 | 152.41 | 176.19 |
| MAE ($), served | 85.47 | 105.08 | 122.30 |
| MAE ($), raw heads | 86.22 | 106.63 | 125.12 |
| MAE ($), zero prediction | 85.47 | 105.06 | 122.27 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0002 | -0.0006 | -0.0012 |
| skill vs zero, raw heads | -0.0184 | -0.0306 | -0.0493 |
| EV, served | 0.0001 | -0.0005 | -0.0009 |
| EV, raw heads | -0.0161 | -0.0292 | -0.0443 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0141 | -0.0087 | -0.0270 |
| corr, Spearman, raw heads | 0.0131 | -0.0164 | -0.0112 |
| mean predicted ($), served | -0.59 | -0.22 | -0.53 |
| mean predicted ($), raw heads | -3.33 | -2.42 | -7.13 |
| mean realised ($) | 3.77 | 5.62 | 7.52 |
| share predicted up, raw heads | 0.2277 | 0.3194 | 0.2611 |
| share realised up | 0.5048 | 0.5069 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.1771 | 0.0892 | 0.0741 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.13 | 77.78 | 90.20 |
| CRPSS vs constant variance | 0.0262 | 0.0207 | 0.0218 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0286 | 0.0267 | 0.0253 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0249 | 0.0224 | 0.0200 |
| NLL | 6.2260 | 6.4009 | 6.5504 |
| PIT KS | 0.0527 | 0.0612 | 0.0530 |
| var / err^2 Spearman | 0.2970 | 0.2800 | 0.2671 |
| coverage of the 90% interval | 0.9139 | 0.9106 | 0.9092 |
| width of the 90% interval ($) | 411.50 | 505.70 | 580.27 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0327 | [-0.0021, 0.0642] | NOISE |
| h1 | 0.0166 | [-0.0170, 0.0520] | NOISE |
| h2 | 0.0236 | [-0.0094, 0.0604] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.177 / h1 0.089 / h2 0.074) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7003 | 0.3570 | 0.5996 |
| abs(d h1) <= abs(d h2) | 0.7773 | 0.6843 | 0.5785 |
| full chain h0 <= h1 <= h2 | 0.5063 | 0.1797 | 0.3109 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6113 | 0.6949 | 0.6910 | 0.4926 |
| expected if the two signs were independent | 0.5498 | 0.5350 | 0.5489 | 0.3743 |

- P(up) unanimity (all three horizons call the same side): 0.8754

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0499 vs 0.0481 (+0.0018): beats, noise (boot z +0.13) | 0.0404 vs 0.0416 (-0.0012): does not beat, noise (boot z -0.08) | 0.0461 vs 0.0454 (+0.0007): beats, noise (boot z +0.04) |
| logreg_lags | direction/auc | 0.5327 vs 0.5359 (-0.0032): does not beat, noise (boot z -0.89) | 0.5268 vs 0.5335 (-0.0067): does not beat, noise (boot z -1.48) | 0.5281 vs 0.5393 (-0.0112): does not beat, noise (boot z -1.57) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0001): beats, noise (DM z +0.22) | 0.2498 vs 0.2501 (+0.0002): beats, noise (DM z +0.33) | 0.2496 vs 0.2490 (-0.0006): does not beat, noise (DM z -0.76) |
| logreg_lags | direction/ece_pos | 0.0118 vs 0.0124 (+0.0006): beats, noise (boot z +0.08) | 0.0146 vs 0.0150 (+0.0005): beats, noise (boot z +0.06) | 0.0139 vs 0.0080 (-0.0059): does not beat, noise (boot z -0.61) |
| logreg_lags | direction/acc | 0.5231 vs 0.5254 (-0.0023): does not beat, noise (DM z -0.29) | 0.5179 vs 0.5226 (-0.0047): does not beat, noise (DM z -0.49) | 0.5204 vs 0.5249 (-0.0044): does not beat, noise (DM z -0.37) |
| logreg_lags | direction/bal_acc | 0.5247 vs 0.5238 (+0.0009): beats, noise (boot z +0.14) | 0.5200 vs 0.5205 (-0.0006): does not beat, noise (boot z -0.07) | 0.5227 vs 0.5222 (+0.0005): beats, noise (boot z +0.06) |
| contrarian | direction/mcc | 0.0499 vs 0.0357 (+0.0141): beats, noise (boot z +0.73) | 0.0404 vs 0.0406 (-0.0002): does not beat, noise (boot z -0.01) | 0.0461 vs 0.0543 (-0.0081): does not beat, noise (boot z -0.34) |
| contrarian | direction/auc | 0.5327 vs 0.5241 (+0.0086): beats, noise (boot z +0.87) | 0.5268 vs 0.5239 (+0.0030): beats, noise (boot z +0.40) | 0.5281 vs 0.5322 (-0.0041): does not beat, noise (boot z -0.39) |
| contrarian | direction/brier | 0.2496 vs 0.2497 (+0.0000): beats, noise (DM z +0.07) | 0.2498 vs 0.2505 (+0.0007): beats, noise (DM z +1.25) | 0.2496 vs 0.2499 (+0.0003): beats, noise (DM z +0.31) |
| contrarian | direction/ece_pos | 0.0118 vs 0.0060 (-0.0058): does not beat, noise (boot z -0.76) | 0.0146 vs 0.0111 (-0.0035): does not beat, noise (boot z -0.47) | 0.0139 vs 0.0126 (-0.0013): does not beat, noise (boot z -0.15) |
| contrarian | direction/acc | 0.5231 vs 0.5201 (+0.0031): beats, noise (DM z +0.26) | 0.5179 vs 0.5224 (-0.0045): does not beat, noise (DM z -0.40) | 0.5204 vs 0.5293 (-0.0088): does not beat, noise (DM z -0.64) |
| contrarian | direction/bal_acc | 0.5247 vs 0.5172 (+0.0075): beats, noise (boot z +0.78) | 0.5200 vs 0.5199 (+0.0001): beats, noise (boot z +0.01) | 0.5227 vs 0.5264 (-0.0037): does not beat, noise (boot z -0.31) |
| class_prior | direction/mcc | 0.0499 vs 0.0000 (+0.0499): beats (boot z +2.27) | 0.0404 vs 0.0000 (+0.0404): beats, noise (boot z +1.61) | 0.0461 vs 0.0000 (+0.0461): beats, noise (boot z +1.78) |
| class_prior | direction/auc | 0.5327 vs 0.5000 (+0.0327): beats (boot z +2.52) | 0.5268 vs 0.5000 (+0.0268): beats, noise (boot z +1.85) | 0.5281 vs 0.5000 (+0.0281): beats, noise (boot z +1.79) |
| class_prior | direction/brier | 0.2496 vs 0.2499 (+0.0003): beats, noise (DM z +0.65) | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.15) | 0.2496 vs 0.2499 (+0.0002): beats, noise (DM z +0.53) |
| class_prior | direction/ece_pos | 0.0118 vs 0.0046 (-0.0072): does not beat, noise (boot z -0.91) | 0.0146 vs 0.0063 (-0.0083): does not beat, noise (boot z -1.19) | 0.0139 vs 0.0036 (-0.0103): does not beat, noise (boot z -1.18) |
| class_prior | direction/acc | 0.5231 vs 0.5106 (+0.0125): beats, noise (DM z +0.69) | 0.5179 vs 0.5127 (+0.0052): beats, noise (DM z +0.25) | 0.5204 vs 0.5124 (+0.0081): beats, noise (DM z +0.34) |
| class_prior | direction/bal_acc | 0.5247 vs 0.5000 (+0.0247): beats (boot z +2.27) | 0.5200 vs 0.5000 (+0.0200): beats, noise (boot z +1.61) | 0.5227 vs 0.5000 (+0.0227): beats, noise (boot z +1.78) |
| zero_delta | delta/rmse | 126.09 vs 126.08 (-0.01, -0.01%): does not beat, noise (DM z -0.16) | 152.45 vs 152.41 (-0.04, -0.03%): does not beat, noise (DM z -0.59) | 176.30 vs 176.19 (-0.10, -0.06%): does not beat, noise (DM z -1.20) |
| zero_delta | delta/mae | 85.47 vs 85.47 (+0.00, +0.00%): beats, noise (DM z +0.03) | 105.08 vs 105.06 (-0.02, -0.02%): does not beat, noise (DM z -0.39) | 122.30 vs 122.27 (-0.03, -0.02%): does not beat, noise (DM z -0.51) |
| mean_delta | delta/rmse | 126.09 vs 126.04 (-0.05, -0.04%): does not beat, noise (DM z -0.55) | 152.45 vs 152.34 (-0.12, -0.08%): does not beat, noise (DM z -1.21) | 176.30 vs 176.08 (-0.22, -0.12%): does not beat, noise (DM z -1.51) |
| mean_delta | delta/mae | 85.47 vs 85.47 (-0.00, -0.00%): does not beat, noise (DM z -0.02) | 105.08 vs 105.05 (-0.03, -0.03%): does not beat, noise (DM z -0.40) | 122.30 vs 122.25 (-0.06, -0.05%): does not beat, noise (DM z -0.48) |
| const_var | variance/crps | 63.13 vs 64.83 (+1.70, +2.62%): beats (DM z +8.70) | 77.78 vs 79.43 (+1.64, +2.07%): beats (DM z +8.97) | 90.20 vs 92.21 (+2.01, +2.18%): beats (DM z +6.49) |
| const_var | variance/nll | 6.2260 vs 6.2556 (+0.0295): beats, noise (DM z +0.84) | 6.4009 vs 6.4452 (+0.0443): beats (DM z +2.79) | 6.5504 vs 6.5899 (+0.0395): beats, noise (DM z +1.66) |
| const_var | variance/pit_ks | 0.0527 vs 0.0700 (+0.0174): beats (boot z +2.21) | 0.0612 vs 0.0710 (+0.0098): beats, noise (boot z +1.50) | 0.0530 vs 0.0667 (+0.0137): beats, noise (boot z +1.63) |
| const_var | variance/corr_var_err2_spearman | 0.2970 vs 0.0000 (+0.2970): beats (boot z +12.32) | 0.2800 vs 0.0000 (+0.2800): beats (boot z +10.38) | 0.2671 vs 0.0000 (+0.2671): beats (boot z +8.88) |
| rv_gauss | variance/crps | 63.13 vs 63.21 (+0.09, +0.13%): beats, noise (DM z +0.65) | 77.78 vs 77.65 (-0.14, -0.18%): does not beat, noise (DM z -0.57) | 90.20 vs 90.37 (+0.17, +0.19%): beats, noise (DM z +0.61) |
| rv_gauss | variance/nll | 6.2260 vs 6.2533 (+0.0272): beats, noise (DM z +1.43) | 6.4009 vs 6.4587 (+0.0578): beats, noise (DM z +1.72) | 6.5504 vs 6.6109 (+0.0604): beats, noise (DM z +1.93) |
| rv_gauss | variance/pit_ks | 0.0527 vs 0.0339 (-0.0188): does not beat, significantly worse (boot z -5.99) | 0.0612 vs 0.0312 (-0.0299): does not beat, significantly worse (boot z -5.98) | 0.0530 vs 0.0262 (-0.0268): does not beat, significantly worse (boot z -5.09) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2970 vs 0.3022 (-0.0052): does not beat, noise (boot z -0.68) | 0.2800 vs 0.2835 (-0.0034): does not beat, noise (boot z -0.49) | 0.2671 vs 0.2775 (-0.0104): does not beat, noise (boot z -0.98) |
| har | variance/crps | 63.13 vs 62.97 (-0.15, -0.24%): does not beat, noise (DM z -1.40) | 77.78 vs 77.31 (-0.48, -0.62%): does not beat, significantly worse (DM z -2.44) | 90.20 vs 89.87 (-0.33, -0.36%): does not beat, noise (DM z -1.46) |
| har | variance/nll | 6.2260 vs 6.2140 (-0.0121): does not beat, noise (DM z -0.66) | 6.4009 vs 6.4098 (+0.0089): beats, noise (DM z +0.35) | 6.5504 vs 6.5548 (+0.0044): beats, noise (DM z +0.18) |
| har | variance/pit_ks | 0.0527 vs 0.0423 (-0.0104): does not beat, significantly worse (boot z -3.64) | 0.0612 vs 0.0391 (-0.0221): does not beat, significantly worse (boot z -5.02) | 0.0530 vs 0.0346 (-0.0184): does not beat, significantly worse (boot z -4.49) |
| har | variance/corr_var_err2_spearman | 0.2970 vs 0.3168 (-0.0198): does not beat, significantly worse (boot z -2.71) | 0.2800 vs 0.3009 (-0.0208): does not beat, significantly worse (boot z -2.88) | 0.2671 vs 0.3000 (-0.0328): does not beat, significantly worse (boot z -2.82) |

## Backtest (costs included)

- n_trades: 413
- total_return: 0.0240
- sharpe_net: 2.6112
- sharpe_gross: 2.6112
- sortino: 3.5469
- max_drawdown: 0.0444
- hit_rate: 0.5642
- hit_rate_gross: 0.5642
- profit_factor: 1.0615
- avg_hold_bars: 11.5932
- exposure: 0.3224
- turnover: 837.0228
- fees_paid: 0.0000
- traded_notional: 8370868.8711
- breakeven_cost_bps: 0.5729
- gross_edge_per_trade_bps: 0.6065
- costs_paid: 0.0000
- gross_pnl: 239.7661
- net_pnl: 239.7661

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 291.5139, indicator 118.1264 (clip 20).
Clipped steps over the run: main 7.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 21.8112 / 58.6301 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3395.0000 / 3746.0000 / 3935.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5769 / 1.8993 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3436.0000 / 3756.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 36.3570 / 101.4334 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3482.0000 / 3685.0000 / 3902.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.7892 / 5.8497 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4153.0000 / 4492.0000 / 4737.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 76.0928 / 92.6374 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3397.0000 / 3708.0000 / 3969.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 291.5139 / 118.1264 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3397.0000 / 3753.0000 / 3944.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.3193 / 26.1962 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3505.0000 / 3814.0000 / 3963.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 22.7542 / 19.9192 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3459.0000 / 3727.0000 / 3876.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.926 (corr skip/tower=0.113), h1=0.867 (corr skip/tower=0.356), h2=0.772 (corr skip/tower=0.267).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-06T01:43:00 .. 2026-06-16T09:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6297, long_above 0.5192, short_below 0.4849, median 0.4967. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.40% | +2.61 | +4.44% | 413 |
| buy and hold | +9.37% | +6.66 | +5.23% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.12% .. +7.59%) | +0.28% | +0.33 | | |

The random null enters at the strategy's rate (0.0410 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 67% of its seeds on net return, 65% on net Sharpe and 67% on gross return.
