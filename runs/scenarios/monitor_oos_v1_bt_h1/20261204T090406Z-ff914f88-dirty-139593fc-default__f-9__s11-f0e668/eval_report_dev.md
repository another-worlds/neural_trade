# Evaluation report - dev split - run `20261204T090406Z-ff914f88-dirty-139593fc-default__f-9__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12533 | 12905 | 13137 |
| n_eff of the scored moves (n scored // bars ahead) | 1253 | 860 | 656 |
| true up-rate | 0.4988 | 0.4929 | 0.4947 |
| calls up (predicted up-rate) | 0.7724 | 0.7964 | 0.8194 |
| accuracy | 0.5299 | 0.5165 | 0.5096 |
| balanced accuracy | 0.5305 | 0.5207 | 0.5130 |
| precision (up) | 0.5186 | 0.5059 | 0.5026 |
| recall / sensitivity (up) | 0.8029 | 0.8173 | 0.8326 |
| specificity (down) | 0.2581 | 0.2240 | 0.1934 |
| F1 (up) | 0.6302 | 0.6250 | 0.6269 |
| MCC | 0.0728 | 0.0513 | 0.0338 |
| AUC | 0.5345 | 0.5270 | 0.5292 |
| AUC unmasked (every bar that moved, no deadband) | 0.5323 | 0.5262 | 0.5274 |
| Brier | 0.2496 | 0.2504 | 0.2505 |
| ECE (positive class) | 0.0175 | 0.0290 | 0.0332 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0012 | 0.0071 | 0.0053 |
| TP / FP / TN / FN | 5020 / 4660 / 1621 / 1232 | 5199 / 5078 / 1466 / 1162 | 5411 / 5354 / 1284 / 1088 |
| Gaussian readout: calls up | 0.6548 | 0.6786 | 0.6906 |
| Gaussian readout: MCC | 0.0049 | 0.0171 | 0.0347 |
| Gaussian readout: AUC | 0.5017 | 0.5082 | 0.5109 |
| Gaussian readout: Brier | 0.2500 | 0.2502 | 0.2502 |
| Gaussian readout: ECE | 0.0060 | 0.0153 | 0.0146 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 263.56 | 322.03 | 371.51 |
| RMSE ($), raw heads | 264.78 | 326.23 | 375.44 |
| RMSE ($), zero prediction | 263.35 | 321.64 | 371.03 |
| MAE ($), served | 183.22 | 221.93 | 254.30 |
| MAE ($), raw heads | 183.88 | 225.17 | 257.52 |
| MAE ($), zero prediction | 183.16 | 221.78 | 254.26 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0016 | -0.0024 | -0.0026 |
| skill vs zero, raw heads | -0.0109 | -0.0287 | -0.0239 |
| EV, served | -0.0011 | -0.0013 | -0.0011 |
| EV, raw heads | -0.0082 | -0.0217 | -0.0166 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0181 | 0.0029 | 0.0087 |
| corr, Spearman, raw heads | -0.0054 | 0.0074 | 0.0183 |
| mean predicted ($), served | 2.39 | 4.96 | 6.65 |
| mean predicted ($), raw heads | 8.85 | 19.27 | 21.59 |
| mean realised ($) | -6.22 | -9.30 | -12.40 |
| share predicted up, raw heads | 0.6530 | 0.6812 | 0.6935 |
| share realised up | 0.4967 | 0.4938 | 0.4948 |
| shrink beta (served = beta x raw, fit on cal) | 0.2695 | 0.2573 | 0.3081 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 134.11 | 163.15 | 188.02 |
| CRPSS vs constant variance | 0.0282 | 0.0265 | 0.0224 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0431 | 0.0418 | 0.0392 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0377 | 0.0361 | 0.0332 |
| NLL | 6.8778 | 7.0805 | 7.2375 |
| PIT KS | 0.0398 | 0.0414 | 0.0462 |
| var / err^2 Spearman | 0.3504 | 0.3580 | 0.3295 |
| coverage of the 90% interval | 0.9016 | 0.9008 | 0.8995 |
| width of the 90% interval ($) | 800.57 | 979.33 | 1120.57 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0014 | [-0.0265, 0.0269] | NOISE |
| h1 | 0.0110 | [-0.0255, 0.0476] | NOISE |
| h2 | 0.0274 | [-0.0098, 0.0640] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.270 / h1 0.257 / h2 0.308) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8547 | 0.8486 | 0.5849 |
| abs(d h1) <= abs(d h2) | 0.6511 | 0.7462 | 0.5669 |
| full chain h0 <= h1 <= h2 | 0.5346 | 0.6196 | 0.2916 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7034 | 0.7384 | 0.8119 | 0.5655 |
| expected if the two signs were independent | 0.5795 | 0.6052 | 0.6224 | 0.4048 |

- P(up) unanimity (all three horizons call the same side): 0.8453

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0728 vs 0.0569 (+0.0158): beats, noise (boot z +1.22) | 0.0513 vs 0.0367 (+0.0147): beats, noise (boot z +1.12) | 0.0338 vs 0.0368 (-0.0030): does not beat, noise (boot z -0.28) |
| logreg_lags | direction/auc | 0.5345 vs 0.5334 (+0.0011): beats, noise (boot z +0.25) | 0.5270 vs 0.5264 (+0.0006): beats, noise (boot z +0.15) | 0.5292 vs 0.5282 (+0.0011): beats, noise (boot z +0.21) |
| logreg_lags | direction/brier | 0.2496 vs 0.2504 (+0.0008): beats, noise (DM z +1.26) | 0.2504 vs 0.2516 (+0.0012): beats (DM z +2.28) | 0.2505 vs 0.2520 (+0.0015): beats (DM z +2.19) |
| logreg_lags | direction/ece_pos | 0.0175 vs 0.0265 (+0.0090): beats, noise (boot z +0.74) | 0.0290 vs 0.0397 (+0.0108): beats (boot z +3.45) | 0.0332 vs 0.0441 (+0.0108): beats (boot z +4.30) |
| logreg_lags | direction/acc | 0.5299 vs 0.5227 (+0.0072): beats, noise (DM z +1.47) | 0.5165 vs 0.5083 (+0.0081): beats, noise (DM z +1.62) | 0.5096 vs 0.5095 (+0.0002): beats, noise (DM z +0.04) |
| logreg_lags | direction/bal_acc | 0.5305 vs 0.5234 (+0.0072): beats, noise (boot z +1.33) | 0.5207 vs 0.5132 (+0.0074): beats, noise (boot z +1.46) | 0.5130 vs 0.5132 (-0.0002): does not beat, noise (boot z -0.04) |
| contrarian | direction/mcc | 0.0728 vs 0.0508 (+0.0220): beats, noise (boot z +0.86) | 0.0513 vs 0.0297 (+0.0216): beats, noise (boot z +0.88) | 0.0338 vs 0.0120 (+0.0218): beats, noise (boot z +0.88) |
| contrarian | direction/auc | 0.5345 vs 0.5350 (-0.0005): does not beat, noise (boot z -0.04) | 0.5270 vs 0.5307 (-0.0037): does not beat, noise (boot z -0.31) | 0.5292 vs 0.5193 (+0.0100): beats, noise (boot z +0.78) |
| contrarian | direction/brier | 0.2496 vs 0.2496 (+0.0000): beats, noise (DM z +0.04) | 0.2504 vs 0.2501 (-0.0003): does not beat, noise (DM z -0.45) | 0.2505 vs 0.2507 (+0.0001): beats, noise (DM z +0.16) |
| contrarian | direction/ece_pos | 0.0175 vs 0.0089 (-0.0086): does not beat, noise (boot z -1.02) | 0.0290 vs 0.0233 (-0.0057): does not beat, noise (boot z -1.20) | 0.0332 vs 0.0250 (-0.0082): does not beat, noise (boot z -1.13) |
| contrarian | direction/acc | 0.5299 vs 0.5222 (+0.0077): beats, noise (DM z +0.76) | 0.5165 vs 0.5099 (+0.0066): beats, noise (DM z +0.67) | 0.5096 vs 0.5026 (+0.0071): beats, noise (DM z +0.69) |
| contrarian | direction/bal_acc | 0.5305 vs 0.5227 (+0.0078): beats, noise (boot z +0.70) | 0.5207 vs 0.5132 (+0.0075): beats, noise (boot z +0.73) | 0.5130 vs 0.5052 (+0.0078): beats, noise (boot z +0.77) |
| class_prior | direction/mcc | 0.0728 vs 0.0000 (+0.0728): beats (boot z +4.03) | 0.0513 vs 0.0000 (+0.0513): beats (boot z +2.42) | 0.0338 vs 0.0000 (+0.0338): beats, noise (boot z +1.53) |
| class_prior | direction/auc | 0.5345 vs 0.5000 (+0.0345): beats (boot z +2.84) | 0.5270 vs 0.5000 (+0.0270): beats, noise (boot z +1.84) | 0.5292 vs 0.5000 (+0.0292): beats, noise (boot z +1.90) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +1.73) | 0.2504 vs 0.2503 (-0.0000): does not beat, noise (DM z -0.05) | 0.2505 vs 0.2504 (-0.0002): does not beat, noise (DM z -0.16) |
| class_prior | direction/ece_pos | 0.0175 vs 0.0085 (-0.0090): does not beat, noise (boot z -0.99) | 0.0290 vs 0.0199 (-0.0091): does not beat, significantly worse (boot z -3.46) | 0.0332 vs 0.0201 (-0.0131): does not beat, significantly worse (boot z -2.75) |
| class_prior | direction/acc | 0.5299 vs 0.4988 (+0.0310): beats (DM z +3.66) | 0.5165 vs 0.4929 (+0.0236): beats (DM z +2.46) | 0.5096 vs 0.4947 (+0.0149): beats, noise (DM z +1.56) |
| class_prior | direction/bal_acc | 0.5305 vs 0.5000 (+0.0305): beats (boot z +4.02) | 0.5207 vs 0.5000 (+0.0207): beats (boot z +2.42) | 0.5130 vs 0.5000 (+0.0130): beats, noise (boot z +1.54) |
| zero_delta | delta/rmse | 263.56 vs 263.35 (-0.22, -0.08%): does not beat, noise (DM z -1.49) | 322.03 vs 321.64 (-0.39, -0.12%): does not beat, noise (DM z -0.90) | 371.51 vs 371.03 (-0.48, -0.13%): does not beat, noise (DM z -0.78) |
| zero_delta | delta/mae | 183.22 vs 183.16 (-0.05, -0.03%): does not beat, noise (DM z -0.51) | 221.93 vs 221.78 (-0.15, -0.07%): does not beat, noise (DM z -0.52) | 254.30 vs 254.26 (-0.05, -0.02%): does not beat, noise (DM z -0.11) |
| mean_delta | delta/rmse | 263.56 vs 263.38 (-0.18, -0.07%): does not beat, noise (DM z -1.35) | 322.03 vs 321.71 (-0.32, -0.10%): does not beat, noise (DM z -0.76) | 371.51 vs 371.13 (-0.38, -0.10%): does not beat, noise (DM z -0.63) |
| mean_delta | delta/mae | 183.22 vs 183.18 (-0.04, -0.02%): does not beat, noise (DM z -0.42) | 221.93 vs 221.81 (-0.12, -0.06%): does not beat, noise (DM z -0.44) | 254.30 vs 254.29 (-0.01, -0.00%): does not beat, noise (DM z -0.02) |
| const_var | variance/crps | 134.11 vs 137.99 (+3.89, +2.82%): beats (DM z +7.21) | 163.15 vs 167.59 (+4.44, +2.65%): beats (DM z +6.34) | 188.02 vs 192.33 (+4.31, +2.24%): beats (DM z +5.13) |
| const_var | variance/nll | 6.8778 vs 7.1842 (+0.3064): beats (DM z +6.83) | 7.0805 vs 7.3736 (+0.2930): beats (DM z +5.60) | 7.2375 vs 7.5099 (+0.2724): beats (DM z +4.90) |
| const_var | variance/pit_ks | 0.0398 vs 0.0496 (+0.0098): beats, noise (boot z +0.82) | 0.0414 vs 0.0487 (+0.0074): beats, noise (boot z +0.59) | 0.0462 vs 0.0460 (-0.0002): does not beat, noise (boot z -0.02) |
| const_var | variance/corr_var_err2_spearman | 0.3504 vs 0.0000 (+0.3504): beats (boot z +15.19) | 0.3580 vs 0.0000 (+0.3580): beats (boot z +13.59) | 0.3295 vs 0.0000 (+0.3295): beats (boot z +11.73) |
| rv_gauss | variance/crps | 134.11 vs 132.80 (-1.31, -0.99%): does not beat, significantly worse (DM z -3.43) | 163.15 vs 161.54 (-1.61, -1.00%): does not beat, significantly worse (DM z -2.79) | 188.02 vs 185.95 (-2.07, -1.11%): does not beat, significantly worse (DM z -2.52) |
| rv_gauss | variance/nll | 6.8778 vs 6.8967 (+0.0190): beats, noise (DM z +1.06) | 7.0805 vs 7.0865 (+0.0059): beats, noise (DM z +0.30) | 7.2375 vs 7.2323 (-0.0052): does not beat, noise (DM z -0.19) |
| rv_gauss | variance/pit_ks | 0.0398 vs 0.0283 (-0.0115): does not beat, noise (boot z -1.43) | 0.0414 vs 0.0293 (-0.0121): does not beat, noise (boot z -1.31) | 0.0462 vs 0.0327 (-0.0135): does not beat, noise (boot z -1.24) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3504 vs 0.3595 (-0.0091): does not beat, noise (boot z -1.00) | 0.3580 vs 0.3516 (+0.0064): beats, noise (boot z +0.64) | 0.3295 vs 0.3417 (-0.0122): does not beat, noise (boot z -0.95) |
| har | variance/crps | 134.11 vs 132.04 (-2.06, -1.56%): does not beat, significantly worse (DM z -5.51) | 163.15 vs 160.59 (-2.56, -1.59%): does not beat, significantly worse (DM z -4.63) | 188.02 vs 184.80 (-3.22, -1.74%): does not beat, significantly worse (DM z -4.29) |
| har | variance/nll | 6.8778 vs 6.8479 (-0.0298): does not beat, significantly worse (DM z -2.21) | 7.0805 vs 7.0421 (-0.0385): does not beat, significantly worse (DM z -2.41) | 7.2375 vs 7.1910 (-0.0465): does not beat, significantly worse (DM z -2.02) |
| har | variance/pit_ks | 0.0398 vs 0.0209 (-0.0189): does not beat, significantly worse (boot z -2.59) | 0.0414 vs 0.0232 (-0.0181): does not beat, significantly worse (boot z -2.16) | 0.0462 vs 0.0274 (-0.0188): does not beat, noise (boot z -1.85) |
| har | variance/corr_var_err2_spearman | 0.3504 vs 0.3781 (-0.0277): does not beat, significantly worse (boot z -3.05) | 0.3580 vs 0.3680 (-0.0100): does not beat, noise (boot z -1.02) | 0.3295 vs 0.3577 (-0.0282): does not beat, significantly worse (boot z -2.12) |

## Backtest (costs included)

- n_trades: 509
- total_return: 0.0284
- sharpe_net: 1.7700
- sharpe_gross: 1.7700
- sortino: 2.5630
- max_drawdown: 0.0988
- hit_rate: 0.5324
- hit_rate_gross: 0.5324
- profit_factor: 1.0283
- avg_hold_bars: 11.8998
- exposure: 0.4079
- turnover: 1043.3401
- fees_paid: 0.0000
- traded_notional: 10433149.1018
- breakeven_cost_bps: 0.5439
- gross_edge_per_trade_bps: 0.6836
- costs_paid: 0.0000
- gross_pnl: 283.7337
- net_pnl: 283.7337

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 62.5086, indicator 69.8221 (clip 20).
Clipped steps over the run: main 7.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 19.3143 / 31.9270 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3519.0000 / 3768.0000 / 4002.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 12.3292 / 52.7524 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3437.0000 / 3790.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 23.9320 / 11.3667 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3506.0000 / 3740.0000 / 3945.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.4822 / 12.2508 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4205.0000 / 4508.0000 / 4761.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.1296 / 17.1302 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3554.0000 / 3798.0000 / 3994.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 62.5086 / 47.3550 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3466.0000 / 3716.0000 / 3916.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.4063 / 39.5205 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3587.0000 / 3886.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.3198 / 32.9747 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3490.0000 / 3751.0000 / 3942.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 22.0515 / 69.8221 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3492.0000 / 3743.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.690 (corr skip/tower=0.562), h1=0.836 (corr skip/tower=0.362), h2=0.707 (corr skip/tower=0.572).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-02T07:31:00 .. 2026-02-12T15:01:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.436, long_above 0.5248, short_below 0.4794, median 0.4992. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.84% | +1.77 | +9.88% | 509 |
| buy and hold | -11.42% | -4.47 | +24.19% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -15.57% .. +14.85%) | +0.29% | +0.14 | | |

The random null enters at the strategy's rate (0.0579 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 61% of its seeds on net return, 56% on net Sharpe and 61% on gross return.
