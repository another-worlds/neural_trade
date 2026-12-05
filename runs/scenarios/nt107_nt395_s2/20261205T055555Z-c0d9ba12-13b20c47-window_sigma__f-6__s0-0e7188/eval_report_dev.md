# Evaluation report - dev split - run `20261205T055555Z-c0d9ba12-13b20c47-window_sigma__f-6__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.3873 | 0.3734 | 0.3579 |
| accuracy | 0.5178 | 0.5273 | 0.5290 |
| balanced accuracy | 0.5161 | 0.5264 | 0.5273 |
| precision (up) | 0.5133 | 0.5320 | 0.5320 |
| recall / sensitivity (up) | 0.4036 | 0.4000 | 0.3855 |
| specificity (down) | 0.6286 | 0.6529 | 0.6690 |
| F1 (up) | 0.4519 | 0.4567 | 0.4471 |
| MCC | 0.0331 | 0.0546 | 0.0569 |
| AUC | 0.5175 | 0.5241 | 0.5227 |
| AUC unmasked (every bar that moved, no deadband) | 0.5143 | 0.5197 | 0.5199 |
| Brier | 0.2497 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0013 | 0.0102 | 0.0124 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1759 / 1668 / 2823 / 2599 | 1962 / 1726 / 3246 / 2943 | 2011 / 1769 / 3576 / 3205 |
| Gaussian readout: calls up | 0.3489 | 0.3228 | 0.3901 |
| Gaussian readout: MCC | 0.0473 | 0.0714 | 0.0781 |
| Gaussian readout: AUC | 0.5229 | 0.5352 | 0.5449 |
| Gaussian readout: Brier | 0.2497 | 0.2496 | 0.2488 |
| Gaussian readout: ECE | 0.0172 | 0.0280 | 0.0221 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.63 | 125.44 | 142.44 |
| RMSE ($), raw heads | 104.74 | 125.64 | 142.86 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.80 | 88.46 | 101.63 |
| MAE ($), raw heads | 72.83 | 88.52 | 101.83 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0003 | 0.0009 | -0.0006 |
| skill vs zero, raw heads | -0.0024 | -0.0023 | -0.0065 |
| EV, served | -0.0005 | 0.0005 | -0.0011 |
| EV, raw heads | -0.0027 | -0.0032 | -0.0074 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0005 | 0.0234 | 0.0152 |
| corr, Spearman, raw heads | 0.0298 | 0.0492 | 0.0520 |
| mean predicted ($), served | -0.43 | -0.83 | -1.17 |
| mean predicted ($), raw heads | -1.06 | -3.93 | -2.33 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.3382 | 0.3120 | 0.3823 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.4078 | 0.2119 | 0.5013 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.18 | 65.77 | 75.09 |
| CRPSS vs constant variance | 0.1047 | 0.1025 | 0.1026 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 5.9868 | 6.1825 | 6.3181 |
| PIT KS | 0.0618 | 0.0658 | 0.0553 |
| var / err^2 Spearman | 0.2758 | 0.2681 | 0.2589 |
| coverage of the 90% interval | 0.8994 | 0.9009 | 0.9061 |
| width of the 90% interval ($) | 325.94 | 401.26 | 463.23 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0105 | [-0.0338, 0.0521] | NOISE |
| h1 | 0.0042 | [-0.0481, 0.0549] | NOISE |
| h2 | -0.0104 | [-0.0634, 0.0372] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.408 / h1 0.212 / h2 0.501) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7971 | 0.5491 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6587 | 0.8931 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4963 | 0.4868 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6868 | 0.7952 | 0.8088 | 0.5687 |
| expected if the two signs were independent | 0.5498 | 0.5577 | 0.5386 | 0.3635 |

- P(up) unanimity (all three horizons call the same side): 0.9257

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0331 vs 0.0439 (-0.0109): does not beat, noise (boot z -0.60) | 0.0546 vs 0.0607 (-0.0061): does not beat, noise (boot z -0.30) | 0.0569 vs 0.0425 (+0.0144): beats, noise (boot z +0.64) |
| logreg_lags | direction/auc | 0.5175 vs 0.5174 (+0.0001): beats, noise (boot z +0.03) | 0.5241 vs 0.5211 (+0.0030): beats, noise (boot z +0.66) | 0.5227 vs 0.5162 (+0.0065): beats, noise (boot z +1.28) |
| logreg_lags | direction/brier | 0.2497 vs 0.2497 (+0.0000): beats, noise (DM z +0.08) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +0.90) | 0.2495 vs 0.2506 (+0.0010): beats, noise (DM z +1.22) |
| logreg_lags | direction/ece_pos | 0.0013 vs 0.0087 (+0.0074): beats, noise (boot z +0.88) | 0.0102 vs 0.0184 (+0.0082): beats, noise (boot z +0.75) | 0.0124 vs 0.0215 (+0.0091): beats, noise (boot z +0.58) |
| logreg_lags | direction/acc | 0.5178 vs 0.5223 (-0.0045): does not beat, noise (DM z -0.47) | 0.5273 vs 0.5269 (+0.0004): beats, noise (DM z +0.04) | 0.5290 vs 0.5205 (+0.0085): beats, noise (DM z +0.75) |
| logreg_lags | direction/bal_acc | 0.5161 vs 0.5180 (-0.0019): does not beat, noise (boot z -0.23) | 0.5264 vs 0.5250 (+0.0015): beats, noise (boot z +0.16) | 0.5273 vs 0.5167 (+0.0106): beats, noise (boot z +1.03) |
| contrarian | direction/mcc | 0.0331 vs 0.0393 (-0.0062): does not beat, noise (boot z -0.27) | 0.0546 vs 0.0507 (+0.0039): beats, noise (boot z +0.15) | 0.0569 vs 0.0357 (+0.0212): beats, noise (boot z +0.90) |
| contrarian | direction/auc | 0.5175 vs 0.5289 (-0.0114): does not beat, noise (boot z -0.80) | 0.5241 vs 0.5290 (-0.0050): does not beat, noise (boot z -0.33) | 0.5227 vs 0.5191 (+0.0037): beats, noise (boot z +0.25) |
| contrarian | direction/brier | 0.2497 vs 0.2491 (-0.0005): does not beat, noise (DM z -1.08) | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -0.76) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.01) |
| contrarian | direction/ece_pos | 0.0013 vs 0.0101 (+0.0088): beats, noise (boot z +1.07) | 0.0102 vs 0.0128 (+0.0026): beats, noise (boot z +0.31) | 0.0124 vs 0.0056 (-0.0068): does not beat, noise (boot z -0.83) |
| contrarian | direction/acc | 0.5178 vs 0.5210 (-0.0032): does not beat, noise (DM z -0.28) | 0.5273 vs 0.5256 (+0.0017): beats, noise (DM z +0.14) | 0.5290 vs 0.5187 (+0.0103): beats, noise (DM z +0.88) |
| contrarian | direction/bal_acc | 0.5161 vs 0.5189 (-0.0028): does not beat, noise (boot z -0.25) | 0.5264 vs 0.5250 (+0.0015): beats, noise (boot z +0.12) | 0.5273 vs 0.5175 (+0.0098): beats, noise (boot z +0.86) |
| class_prior | direction/mcc | 0.0331 vs 0.0000 (+0.0331): beats, noise (boot z +1.37) | 0.0546 vs 0.0000 (+0.0546): beats, noise (boot z +1.95) | 0.0569 vs 0.0000 (+0.0569): beats, noise (boot z +1.85) |
| class_prior | direction/auc | 0.5175 vs 0.5000 (+0.0175): beats, noise (boot z +1.17) | 0.5241 vs 0.5000 (+0.0241): beats, noise (boot z +1.35) | 0.5227 vs 0.5000 (+0.0227): beats, noise (boot z +1.13) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.52) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.78) | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +0.63) |
| class_prior | direction/ece_pos | 0.0013 vs 0.0035 (+0.0021): beats, noise (boot z +0.35) | 0.0102 vs 0.0002 (-0.0100): does not beat, noise (boot z -1.20) | 0.0124 vs 0.0021 (-0.0103): does not beat, noise (boot z -1.03) |
| class_prior | direction/acc | 0.5178 vs 0.5075 (+0.0103): beats, noise (DM z +0.65) | 0.5273 vs 0.5034 (+0.0239): beats, noise (DM z +1.38) | 0.5290 vs 0.5061 (+0.0229): beats, noise (DM z +1.24) |
| class_prior | direction/bal_acc | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +1.38) | 0.5264 vs 0.5000 (+0.0264): beats (boot z +1.96) | 0.5273 vs 0.5000 (+0.0273): beats, noise (boot z +1.86) |
| zero_delta | delta/rmse | 104.63 vs 104.62 (-0.02, -0.01%): does not beat, noise (DM z -0.22) | 125.44 vs 125.50 (+0.05, +0.04%): beats, noise (DM z +0.63) | 142.44 vs 142.40 (-0.04, -0.03%): does not beat, noise (DM z -0.15) |
| zero_delta | delta/mae | 72.80 vs 72.82 (+0.02, +0.03%): beats, noise (DM z +0.53) | 88.46 vs 88.53 (+0.07, +0.08%): beats, noise (DM z +1.26) | 101.63 vs 101.73 (+0.10, +0.10%): beats, noise (DM z +0.53) |
| mean_delta | delta/rmse | 104.63 vs 104.64 (+0.01, +0.01%): beats, noise (DM z +0.10) | 125.44 vs 125.54 (+0.10, +0.08%): beats, noise (DM z +0.96) | 142.44 vs 142.47 (+0.02, +0.02%): beats, noise (DM z +0.08) |
| mean_delta | delta/mae | 72.80 vs 72.83 (+0.03, +0.04%): beats, noise (DM z +0.60) | 88.46 vs 88.54 (+0.08, +0.10%): beats, noise (DM z +1.15) | 101.63 vs 101.75 (+0.11, +0.11%): beats, noise (DM z +0.55) |
| const_var | variance/crps | 54.18 vs 60.52 (+6.34, +10.47%): beats (DM z +20.15) | 65.77 vs 73.28 (+7.51, +10.25%): beats (DM z +16.14) | 75.09 vs 83.67 (+8.58, +10.26%): beats (DM z +13.38) |
| const_var | variance/nll | 5.9868 vs 6.2182 (+0.2314): beats (DM z +13.58) | 6.1825 vs 6.4110 (+0.2285): beats (DM z +12.04) | 6.3181 vs 6.5428 (+0.2248): beats (DM z +9.62) |
| const_var | variance/pit_ks | 0.0618 vs 0.1580 (+0.0961): beats (boot z +15.55) | 0.0658 vs 0.1594 (+0.0936): beats (boot z +14.89) | 0.0553 vs 0.1590 (+0.1037): beats (boot z +14.20) |
| const_var | variance/corr_var_err2_spearman | 0.2758 vs 0.0000 (+0.2758): beats (boot z +11.15) | 0.2681 vs 0.0000 (+0.2681): beats (boot z +9.74) | 0.2589 vs 0.0000 (+0.2589): beats (boot z +8.38) |
| rv_gauss | variance/crps | 54.18 vs 53.56 (-0.62, -1.17%): does not beat, significantly worse (DM z -5.21) | 65.77 vs 64.99 (-0.78, -1.20%): does not beat, significantly worse (DM z -4.48) | 75.09 vs 74.54 (-0.55, -0.74%): does not beat, significantly worse (DM z -2.65) |
| rv_gauss | variance/nll | 5.9868 vs 6.0292 (+0.0424): beats (DM z +2.77) | 6.1825 vs 6.2250 (+0.0425): beats (DM z +2.44) | 6.3181 vs 6.3620 (+0.0439): beats (DM z +2.61) |
| rv_gauss | variance/pit_ks | 0.0618 vs 0.0283 (-0.0336): does not beat, significantly worse (boot z -4.65) | 0.0658 vs 0.0281 (-0.0377): does not beat, significantly worse (boot z -4.51) | 0.0553 vs 0.0272 (-0.0281): does not beat, significantly worse (boot z -2.99) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2758 vs 0.2814 (-0.0056): does not beat, noise (boot z -1.94) | 0.2681 vs 0.2695 (-0.0014): does not beat, noise (boot z -0.81) | 0.2589 vs 0.2566 (+0.0023): beats, noise (boot z +0.80) |
| har | variance/crps | 54.18 vs 53.30 (-0.89, -1.66%): does not beat, significantly worse (DM z -6.22) | 65.77 vs 64.58 (-1.19, -1.84%): does not beat, significantly worse (DM z -5.67) | 75.09 vs 73.98 (-1.11, -1.50%): does not beat, significantly worse (DM z -4.19) |
| har | variance/nll | 5.9868 vs 5.9896 (+0.0028): beats, noise (DM z +0.21) | 6.1825 vs 6.1769 (-0.0055): does not beat, noise (DM z -0.42) | 6.3181 vs 6.3060 (-0.0121): does not beat, noise (DM z -1.05) |
| har | variance/pit_ks | 0.0618 vs 0.0229 (-0.0389): does not beat, significantly worse (boot z -7.64) | 0.0658 vs 0.0220 (-0.0438): does not beat, significantly worse (boot z -8.94) | 0.0553 vs 0.0213 (-0.0341): does not beat, significantly worse (boot z -6.13) |
| har | variance/corr_var_err2_spearman | 0.2758 vs 0.3020 (-0.0262): does not beat, significantly worse (boot z -2.90) | 0.2681 vs 0.2984 (-0.0303): does not beat, significantly worse (boot z -3.23) | 0.2589 vs 0.2894 (-0.0305): does not beat, significantly worse (boot z -2.79) |

## Backtest (costs included)

- n_trades: 345
- total_return: 0.0361
- sharpe_net: 6.0510
- sharpe_gross: 6.0510
- sortino: 8.4481
- max_drawdown: 0.0247
- hit_rate: 0.5536
- hit_rate_gross: 0.5536
- profit_factor: 1.1688
- avg_hold_bars: 13.8812
- exposure: 0.3225
- turnover: 706.3739
- fees_paid: 0.0000
- traded_notional: 7063990.6355
- breakeven_cost_bps: 1.0225
- gross_edge_per_trade_bps: 1.0435
- costs_paid: 0.0000
- gross_pnl: 361.1450
- net_pnl: 361.1450

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 28.4353, indicator 88.5922 (clip 20).
Clipped steps over the run: main 4.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.4353 / 3.4051 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2057 / 13.4286 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.5212 / 7.1454 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.1507 / 17.4707 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.5569 / 47.5269 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.6636 / 88.5922 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.6431 / 37.3428 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=0.757), h1=0.983 (corr skip/tower=0.787), h2=0.980 (corr skip/tower=0.805).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3767, long_above 0.5162, short_below 0.4657, median 0.4904. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.61% | +6.05 | +2.47% | 345 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.33% .. +3.95%) | -0.19% | -0.33 | | |

The random null enters at the strategy's rate (0.0343 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 93% of its seeds on net return, 92% on net Sharpe and 93% on gross return.
