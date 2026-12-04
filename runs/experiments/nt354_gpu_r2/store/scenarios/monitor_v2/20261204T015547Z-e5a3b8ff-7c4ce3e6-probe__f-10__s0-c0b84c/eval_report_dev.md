# Evaluation report - dev split - run `20261204T015547Z-e5a3b8ff-7c4ce3e6-probe__f-10__s0-c0b84c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5898 | 0.6899 | 0.6593 |
| accuracy | 0.5214 | 0.5294 | 0.5366 |
| balanced accuracy | 0.5198 | 0.5250 | 0.5327 |
| precision (up) | 0.5259 | 0.5298 | 0.5373 |
| recall / sensitivity (up) | 0.6092 | 0.7143 | 0.6912 |
| specificity (down) | 0.4304 | 0.3357 | 0.3741 |
| F1 (up) | 0.5645 | 0.6084 | 0.6046 |
| MCC | 0.0402 | 0.0540 | 0.0689 |
| AUC | 0.5212 | 0.5291 | 0.5406 |
| AUC unmasked (every bar that moved, no deadband) | 0.5195 | 0.5203 | 0.5291 |
| Brier | 0.2496 | 0.2495 | 0.2491 |
| ECE (positive class) | 0.0118 | 0.0188 | 0.0250 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2686 / 2421 / 1829 / 1723 | 3548 / 3149 / 1591 / 1419 | 3646 / 3140 / 1877 / 1629 |
| Gaussian readout: calls up | 0.7955 | 0.7427 | 0.7434 |
| Gaussian readout: MCC | 0.0348 | 0.0454 | 0.0519 |
| Gaussian readout: AUC | 0.5276 | 0.5320 | 0.5224 |
| Gaussian readout: Brier | 0.2498 | 0.2494 | 0.2498 |
| Gaussian readout: ECE | 0.0167 | 0.0158 | 0.0241 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.28 | 154.33 | 178.53 |
| RMSE ($), raw heads | 126.60 | 155.68 | 182.63 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.29 | 101.64 | 118.14 |
| MAE ($), raw heads | 84.42 | 103.80 | 123.67 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | 0.0012 | 0.0004 |
| skill vs zero, raw heads | -0.0209 | -0.0164 | -0.0459 |
| EV, served | 0.0002 | 0.0007 | 0.0000 |
| EV, raw heads | -0.0123 | -0.0131 | -0.0349 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0229 | 0.0266 | 0.0053 |
| corr, Spearman, raw heads | 0.0280 | 0.0297 | 0.0185 |
| mean predicted ($), served | 0.55 | 1.91 | 1.31 |
| mean predicted ($), raw heads | 14.95 | 14.33 | 25.59 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8368 | 0.7781 | 0.7715 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0366 | 0.1330 | 0.0512 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.31 | 76.56 | 89.86 |
| CRPSS vs constant variance | 0.1466 | 0.1429 | 0.1307 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1484 | 6.3443 | 6.5195 |
| PIT KS | 0.0981 | 0.0885 | 0.1058 |
| var / err^2 Spearman | 0.3486 | 0.3329 | 0.3351 |
| coverage of the 90% interval | 0.8921 | 0.8840 | 0.8785 |
| width of the 90% interval ($) | 346.22 | 418.25 | 477.70 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0069 | [-0.0280, 0.0423] | NOISE |
| h1 | -0.0111 | [-0.0517, 0.0207] | NOISE |
| h2 | 0.0072 | [-0.0375, 0.0452] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.037 / h1 0.133 / h2 0.051) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6056 | 0.9581 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8074 | 0.1751 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.4892 | 0.1415 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6674 | 0.7584 | 0.7637 | 0.5862 |
| expected if the two signs were independent | 0.5853 | 0.6220 | 0.5989 | 0.4595 |

- P(up) unanimity (all three horizons call the same side): 0.8160

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0402 vs 0.0008 (+0.0394): beats (boot z +2.52) | 0.0540 vs 0.0176 (+0.0364): beats, noise (boot z +1.54) | 0.0689 vs 0.0411 (+0.0278): beats, noise (boot z +1.07) |
| logreg_lags | direction/auc | 0.5212 vs 0.5127 (+0.0085): beats, noise (boot z +1.89) | 0.5291 vs 0.5147 (+0.0144): beats (boot z +2.08) | 0.5406 vs 0.5271 (+0.0135): beats, noise (boot z +1.46) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +1.00) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.15) | 0.2491 vs 0.2495 (+0.0003): beats, noise (DM z +1.09) |
| logreg_lags | direction/ece_pos | 0.0118 vs 0.0173 (+0.0055): beats, noise (boot z +0.47) | 0.0188 vs 0.0174 (-0.0014): does not beat, noise (boot z -0.13) | 0.0250 vs 0.0170 (-0.0079): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/acc | 0.5214 vs 0.4986 (+0.0229): beats (DM z +2.42) | 0.5294 vs 0.5060 (+0.0234): beats, noise (DM z +1.60) | 0.5366 vs 0.5179 (+0.0188): beats, noise (DM z +1.25) |
| logreg_lags | direction/bal_acc | 0.5198 vs 0.5004 (+0.0194): beats (boot z +2.53) | 0.5250 vs 0.5086 (+0.0164): beats, noise (boot z +1.46) | 0.5327 vs 0.5202 (+0.0125): beats, noise (boot z +1.01) |
| contrarian | direction/mcc | 0.0402 vs 0.0009 (+0.0393): beats, noise (boot z +1.90) | 0.0540 vs 0.0099 (+0.0441): beats, noise (boot z +1.67) | 0.0689 vs 0.0239 (+0.0450): beats, noise (boot z +1.56) |
| contrarian | direction/auc | 0.5212 vs 0.5048 (+0.0164): beats, noise (boot z +1.91) | 0.5291 vs 0.5139 (+0.0151): beats, noise (boot z +1.69) | 0.5406 vs 0.5316 (+0.0091): beats, noise (boot z +0.85) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.45) | 0.2495 vs 0.2499 (+0.0005): beats, noise (DM z +1.35) | 0.2491 vs 0.2494 (+0.0002): beats, noise (DM z +0.64) |
| contrarian | direction/ece_pos | 0.0118 vs 0.0150 (+0.0031): beats, noise (boot z +0.29) | 0.0188 vs 0.0169 (-0.0019): does not beat, noise (boot z -0.17) | 0.0250 vs 0.0167 (-0.0083): does not beat, noise (boot z -0.68) |
| contrarian | direction/acc | 0.5214 vs 0.4976 (+0.0238): beats, noise (DM z +1.94) | 0.5294 vs 0.5015 (+0.0279): beats, noise (DM z +1.71) | 0.5366 vs 0.5075 (+0.0291): beats, noise (DM z +1.64) |
| contrarian | direction/bal_acc | 0.5198 vs 0.5004 (+0.0194): beats, noise (boot z +1.94) | 0.5250 vs 0.5048 (+0.0202): beats, noise (boot z +1.63) | 0.5327 vs 0.5114 (+0.0213): beats, noise (boot z +1.56) |
| class_prior | direction/mcc | 0.0402 vs 0.0000 (+0.0402): beats, noise (boot z +1.76) | 0.0540 vs 0.0000 (+0.0540): beats (boot z +2.25) | 0.0689 vs 0.0000 (+0.0689): beats (boot z +2.47) |
| class_prior | direction/auc | 0.5212 vs 0.5000 (+0.0212): beats, noise (boot z +1.49) | 0.5291 vs 0.5000 (+0.0291): beats, noise (boot z +1.92) | 0.5406 vs 0.5000 (+0.0406): beats (boot z +2.41) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.44) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.52) | 0.2491 vs 0.2501 (+0.0009): beats, noise (DM z +1.89) |
| class_prior | direction/ece_pos | 0.0118 vs 0.0131 (+0.0012): beats, noise (boot z +0.15) | 0.0188 vs 0.0150 (-0.0038): does not beat, noise (boot z -0.39) | 0.0250 vs 0.0157 (-0.0093): does not beat, noise (boot z -0.75) |
| class_prior | direction/acc | 0.5214 vs 0.4908 (+0.0306): beats, noise (DM z +1.50) | 0.5294 vs 0.4883 (+0.0411): beats, noise (DM z +1.60) | 0.5366 vs 0.4875 (+0.0492): beats, noise (DM z +1.81) |
| class_prior | direction/bal_acc | 0.5198 vs 0.5000 (+0.0198): beats, noise (boot z +1.76) | 0.5250 vs 0.5000 (+0.0250): beats (boot z +2.26) | 0.5327 vs 0.5000 (+0.0327): beats (boot z +2.47) |
| zero_delta | delta/rmse | 125.28 vs 125.30 (+0.02, +0.02%): beats, noise (DM z +1.50) | 154.33 vs 154.43 (+0.09, +0.06%): beats, noise (DM z +1.03) | 178.53 vs 178.57 (+0.04, +0.02%): beats, noise (DM z +0.67) |
| zero_delta | delta/mae | 82.29 vs 82.32 (+0.03, +0.04%): beats, noise (DM z +1.88) | 101.64 vs 101.69 (+0.05, +0.05%): beats, noise (DM z +0.65) | 118.14 vs 118.17 (+0.03, +0.02%): beats, noise (DM z +0.51) |
| mean_delta | delta/rmse | 125.28 vs 125.37 (+0.09, +0.07%): beats, noise (DM z +1.58) | 154.33 vs 154.55 (+0.22, +0.14%): beats, noise (DM z +1.46) | 178.53 vs 178.76 (+0.23, +0.13%): beats, noise (DM z +1.34) |
| mean_delta | delta/mae | 82.29 vs 82.39 (+0.10, +0.12%): beats, noise (DM z +1.81) | 101.64 vs 101.77 (+0.13, +0.13%): beats, noise (DM z +0.96) | 118.14 vs 118.30 (+0.16, +0.14%): beats, noise (DM z +1.00) |
| const_var | variance/crps | 62.31 vs 73.01 (+10.71, +14.66%): beats (DM z +32.33) | 76.56 vs 89.33 (+12.76, +14.29%): beats (DM z +23.38) | 89.86 vs 103.37 (+13.51, +13.07%): beats (DM z +21.98) |
| const_var | variance/nll | 6.1484 vs 6.4391 (+0.2906): beats (DM z +15.74) | 6.3443 vs 6.6337 (+0.2894): beats (DM z +12.45) | 6.5195 vs 6.7746 (+0.2551): beats (DM z +12.57) |
| const_var | variance/pit_ks | 0.0981 vs 0.1872 (+0.0891): beats (boot z +21.37) | 0.0885 vs 0.1888 (+0.1003): beats (boot z +14.72) | 0.1058 vs 0.1889 (+0.0831): beats (boot z +18.54) |
| const_var | variance/corr_var_err2_spearman | 0.3486 vs 0.0000 (+0.3486): beats (boot z +12.91) | 0.3329 vs 0.0000 (+0.3329): beats (boot z +11.28) | 0.3351 vs 0.0000 (+0.3351): beats (boot z +11.04) |
| rv_gauss | variance/crps | 62.31 vs 60.31 (-1.99, -3.30%): does not beat, significantly worse (DM z -9.02) | 76.56 vs 74.73 (-1.84, -2.46%): does not beat, significantly worse (DM z -5.68) | 89.86 vs 87.11 (-2.75, -3.16%): does not beat, significantly worse (DM z -6.09) |
| rv_gauss | variance/nll | 6.1484 vs 6.1853 (+0.0369): beats, noise (DM z +0.93) | 6.3443 vs 6.4271 (+0.0828): beats, noise (DM z +1.81) | 6.5195 vs 6.5912 (+0.0717): beats, noise (DM z +1.36) |
| rv_gauss | variance/pit_ks | 0.0981 vs 0.0285 (-0.0697): does not beat, significantly worse (boot z -8.26) | 0.0885 vs 0.0362 (-0.0523): does not beat, significantly worse (boot z -5.00) | 0.1058 vs 0.0405 (-0.0653): does not beat, significantly worse (boot z -5.78) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3486 vs 0.3612 (-0.0126): does not beat, noise (boot z -1.55) | 0.3329 vs 0.3506 (-0.0177): does not beat, noise (boot z -1.86) | 0.3351 vs 0.3413 (-0.0062): does not beat, noise (boot z -0.68) |
| har | variance/crps | 62.31 vs 60.06 (-2.25, -3.74%): does not beat, significantly worse (DM z -10.25) | 76.56 vs 74.29 (-2.27, -3.06%): does not beat, significantly worse (DM z -7.16) | 89.86 vs 86.52 (-3.34, -3.86%): does not beat, significantly worse (DM z -7.92) |
| har | variance/nll | 6.1484 vs 6.1874 (+0.0389): beats, noise (DM z +0.75) | 6.3443 vs 6.3925 (+0.0482): beats, noise (DM z +0.95) | 6.5195 vs 6.5343 (+0.0148): beats, noise (DM z +0.28) |
| har | variance/pit_ks | 0.0981 vs 0.0277 (-0.0704): does not beat, significantly worse (boot z -8.30) | 0.0885 vs 0.0310 (-0.0575): does not beat, significantly worse (boot z -5.55) | 0.1058 vs 0.0331 (-0.0728): does not beat, significantly worse (boot z -6.55) |
| har | variance/corr_var_err2_spearman | 0.3486 vs 0.3674 (-0.0188): does not beat, significantly worse (boot z -2.68) | 0.3329 vs 0.3568 (-0.0239): does not beat, significantly worse (boot z -2.57) | 0.3351 vs 0.3464 (-0.0113): does not beat, noise (boot z -1.22) |

## Backtest (costs included)

- n_trades: 398
- total_return: -0.0008
- sharpe_net: -0.0068
- sharpe_gross: -0.0068
- sortino: -0.0094
- max_drawdown: 0.0319
- hit_rate: 0.5930
- hit_rate_gross: 0.5930
- profit_factor: 0.9972
- avg_hold_bars: 10.4171
- exposure: 0.2792
- turnover: 801.7100
- fees_paid: 0.0000
- traded_notional: 8017062.0217
- breakeven_cost_bps: -0.0190
- gross_edge_per_trade_bps: -0.0014
- costs_paid: 0.0000
- gross_pnl: -7.6085
- net_pnl: -7.6085

## Training health

4 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9597, indicator 110.7256 (clip 20).
Clipped steps over the run: main 1.0000, indicator 1.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 6.1550 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.7032 / 2.5182 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.1269 / 2.5770 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.2544 / 110.7256 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.410), h1=0.956 (corr skip/tower=0.278), h2=0.943 (corr skip/tower=0.386).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4816, long_above 0.5160, short_below 0.4825, median 0.5034. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.08% | -0.01 | +3.19% | 398 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.78% .. +3.94%) | +0.04% | +0.06 | | |

The random null enters at the strategy's rate (0.0372 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 43% of its seeds on net return, 44% on net Sharpe and 43% on gross return.
