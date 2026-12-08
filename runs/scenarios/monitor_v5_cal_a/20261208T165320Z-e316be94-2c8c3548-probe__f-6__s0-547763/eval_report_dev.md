# Evaluation report - dev split - run `20261208T165320Z-e316be94-2c8c3548-probe__f-6__s0-547763`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2466 | 0.2273 | 0.2025 |
| accuracy | 0.5231 | 0.5250 | 0.5200 |
| balanced accuracy | 0.5193 | 0.5231 | 0.5164 |
| precision (up) | 0.5316 | 0.5474 | 0.5344 |
| recall / sensitivity (up) | 0.2662 | 0.2506 | 0.2191 |
| specificity (down) | 0.7724 | 0.7957 | 0.8137 |
| F1 (up) | 0.3547 | 0.3438 | 0.3108 |
| MCC | 0.0448 | 0.0551 | 0.0408 |
| AUC | 0.5168 | 0.5164 | 0.5131 |
| AUC unmasked (every bar that moved, no deadband) | 0.5122 | 0.5138 | 0.5115 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0114 | 0.0141 | 0.0104 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1160 / 1022 / 3469 / 3198 | 1229 / 1016 / 3956 / 3676 | 1143 / 996 / 4349 / 4073 |
| Gaussian readout: calls up | 0.7619 | 0.6832 | 0.4832 |
| Gaussian readout: MCC | 0.0088 | -0.0105 | -0.0001 |
| Gaussian readout: AUC | 0.5029 | 0.4944 | 0.5117 |
| Gaussian readout: Brier | 0.2509 | 0.2505 | 0.2499 |
| Gaussian readout: ECE | 0.0222 | 0.0204 | 0.0143 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.84 | 125.71 | 142.51 |
| RMSE ($), raw heads | 106.15 | 128.22 | 145.72 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.96 | 88.64 | 101.73 |
| MAE ($), raw heads | 74.13 | 90.80 | 104.28 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0043 | -0.0035 | -0.0015 |
| skill vs zero, raw heads | -0.0295 | -0.0438 | -0.0472 |
| EV, served | -0.0017 | -0.0018 | -0.0012 |
| EV, raw heads | -0.0173 | -0.0308 | -0.0459 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0103 | 0.0004 | 0.0122 |
| corr, Spearman, raw heads | 0.0075 | 0.0004 | 0.0165 |
| mean predicted ($), served | 3.43 | 2.67 | 0.49 |
| mean predicted ($), raw heads | 9.32 | 11.10 | 2.25 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7801 | 0.7002 | 0.4749 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3677 | 0.2406 | 0.2179 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.22 | 67.10 | 76.85 |
| CRPSS vs constant variance | 0.0877 | 0.0843 | 0.0816 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0371 | 6.2362 | 6.3749 |
| PIT KS | 0.1061 | 0.1085 | 0.1057 |
| var / err^2 Spearman | 0.2801 | 0.2802 | 0.2597 |
| coverage of the 90% interval | 0.8979 | 0.9002 | 0.9057 |
| width of the 90% interval ($) | 325.27 | 401.19 | 461.67 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0019 | [-0.0484, 0.0479] | NOISE |
| h1 | -0.0135 | [-0.0690, 0.0385] | NOISE |
| h2 | -0.0179 | [-0.0708, 0.0398] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.368 / h1 0.241 / h2 0.218) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7577 | 0.4965 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6359 | 0.5846 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4452 | 0.2829 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3452 | 0.4184 | 0.6270 | 0.2796 |
| expected if the two signs were independent | 0.3338 | 0.3794 | 0.5160 | 0.2249 |

- P(up) unanimity (all three horizons call the same side): 0.9465

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0448 vs 0.0439 (+0.0009): beats, noise (boot z +0.12) | 0.0551 vs 0.0607 (-0.0055): does not beat, noise (boot z -0.96) | 0.0408 vs 0.0425 (-0.0017): does not beat, noise (boot z -0.28) |
| logreg_lags | direction/auc | 0.5168 vs 0.5174 (-0.0005): does not beat, noise (boot z -0.19) | 0.5164 vs 0.5211 (-0.0046): does not beat, noise (boot z -1.32) | 0.5131 vs 0.5162 (-0.0031): does not beat, noise (boot z -0.69) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.30) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.51) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.76) |
| logreg_lags | direction/ece_pos | 0.0114 vs 0.0087 (-0.0026): does not beat, noise (boot z -0.23) | 0.0141 vs 0.0184 (+0.0043): beats, noise (boot z +0.36) | 0.0104 vs 0.0215 (+0.0111): beats, noise (boot z +0.74) |
| logreg_lags | direction/acc | 0.5231 vs 0.5223 (+0.0008): beats, noise (DM z +0.27) | 0.5250 vs 0.5269 (-0.0019): does not beat, noise (DM z -0.82) | 0.5200 vs 0.5205 (-0.0005): does not beat, noise (DM z -0.20) |
| logreg_lags | direction/bal_acc | 0.5193 vs 0.5180 (+0.0013): beats, noise (boot z +0.43) | 0.5231 vs 0.5250 (-0.0018): does not beat, noise (boot z -0.79) | 0.5164 vs 0.5167 (-0.0003): does not beat, noise (boot z -0.14) |
| contrarian | direction/mcc | 0.0448 vs 0.0393 (+0.0055): beats, noise (boot z +0.21) | 0.0551 vs 0.0507 (+0.0044): beats, noise (boot z +0.15) | 0.0408 vs 0.0357 (+0.0051): beats, noise (boot z +0.17) |
| contrarian | direction/auc | 0.5168 vs 0.5289 (-0.0120): does not beat, noise (boot z -0.83) | 0.5164 vs 0.5290 (-0.0126): does not beat, noise (boot z -0.84) | 0.5131 vs 0.5191 (-0.0059): does not beat, noise (boot z -0.38) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -1.19) | 0.2497 vs 0.2491 (-0.0006): does not beat, noise (DM z -1.43) | 0.2498 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.59) |
| contrarian | direction/ece_pos | 0.0114 vs 0.0101 (-0.0012): does not beat, noise (boot z -0.16) | 0.0141 vs 0.0128 (-0.0013): does not beat, noise (boot z -0.14) | 0.0104 vs 0.0056 (-0.0048): does not beat, noise (boot z -0.63) |
| contrarian | direction/acc | 0.5231 vs 0.5210 (+0.0021): beats, noise (DM z +0.18) | 0.5250 vs 0.5256 (-0.0006): does not beat, noise (DM z -0.04) | 0.5200 vs 0.5187 (+0.0013): beats, noise (DM z +0.09) |
| contrarian | direction/bal_acc | 0.5193 vs 0.5189 (+0.0004): beats, noise (boot z +0.04) | 0.5231 vs 0.5250 (-0.0019): does not beat, noise (boot z -0.14) | 0.5164 vs 0.5175 (-0.0011): does not beat, noise (boot z -0.09) |
| class_prior | direction/mcc | 0.0448 vs 0.0000 (+0.0448): beats, noise (boot z +1.86) | 0.0551 vs 0.0000 (+0.0551): beats (boot z +1.99) | 0.0408 vs 0.0000 (+0.0408): beats, noise (boot z +1.35) |
| class_prior | direction/auc | 0.5168 vs 0.5000 (+0.0168): beats, noise (boot z +1.12) | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +0.95) | 0.5131 vs 0.5000 (+0.0131): beats, noise (boot z +0.69) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.21) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.86) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.56) |
| class_prior | direction/ece_pos | 0.0114 vs 0.0035 (-0.0079): does not beat, noise (boot z -1.15) | 0.0141 vs 0.0002 (-0.0139): does not beat, noise (boot z -1.61) | 0.0104 vs 0.0021 (-0.0083): does not beat, noise (boot z -1.09) |
| class_prior | direction/acc | 0.5231 vs 0.5075 (+0.0156): beats, noise (DM z +1.25) | 0.5250 vs 0.5034 (+0.0216): beats, noise (DM z +1.61) | 0.5200 vs 0.5061 (+0.0139): beats, noise (DM z +1.02) |
| class_prior | direction/bal_acc | 0.5193 vs 0.5000 (+0.0193): beats, noise (boot z +1.89) | 0.5231 vs 0.5000 (+0.0231): beats (boot z +2.03) | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +1.38) |
| zero_delta | delta/rmse | 104.84 vs 104.62 (-0.22, -0.21%): does not beat, noise (DM z -0.99) | 125.71 vs 125.50 (-0.22, -0.17%): does not beat, noise (DM z -1.07) | 142.51 vs 142.40 (-0.11, -0.07%): does not beat, noise (DM z -0.40) |
| zero_delta | delta/mae | 72.96 vs 72.82 (-0.13, -0.19%): does not beat, noise (DM z -1.11) | 88.64 vs 88.53 (-0.11, -0.12%): does not beat, noise (DM z -0.84) | 101.73 vs 101.73 (-0.00, -0.00%): does not beat, noise (DM z -0.00) |
| mean_delta | delta/rmse | 104.84 vs 104.64 (-0.20, -0.19%): does not beat, noise (DM z -0.92) | 125.71 vs 125.54 (-0.18, -0.14%): does not beat, noise (DM z -0.91) | 142.51 vs 142.47 (-0.04, -0.03%): does not beat, noise (DM z -0.16) |
| mean_delta | delta/mae | 72.96 vs 72.83 (-0.13, -0.18%): does not beat, noise (DM z -1.13) | 88.64 vs 88.54 (-0.10, -0.11%): does not beat, noise (DM z -0.80) | 101.73 vs 101.75 (+0.01, +0.01%): beats, noise (DM z +0.07) |
| const_var | variance/crps | 55.22 vs 60.52 (+5.31, +8.77%): beats (DM z +25.29) | 67.10 vs 73.28 (+6.18, +8.43%): beats (DM z +21.85) | 76.85 vs 83.67 (+6.83, +8.16%): beats (DM z +18.85) |
| const_var | variance/nll | 6.0371 vs 6.2182 (+0.1811): beats (DM z +19.08) | 6.2362 vs 6.4110 (+0.1748): beats (DM z +18.91) | 6.3749 vs 6.5428 (+0.1680): beats (DM z +17.27) |
| const_var | variance/pit_ks | 0.1061 vs 0.1580 (+0.0519): beats (boot z +15.53) | 0.1085 vs 0.1594 (+0.0509): beats (boot z +14.40) | 0.1057 vs 0.1590 (+0.0533): beats (boot z +20.63) |
| const_var | variance/corr_var_err2_spearman | 0.2801 vs 0.0000 (+0.2801): beats (boot z +11.24) | 0.2802 vs 0.0000 (+0.2802): beats (boot z +10.38) | 0.2597 vs 0.0000 (+0.2597): beats (boot z +8.45) |
| rv_gauss | variance/crps | 55.22 vs 53.56 (-1.66, -3.10%): does not beat, significantly worse (DM z -8.31) | 67.10 vs 64.99 (-2.11, -3.25%): does not beat, significantly worse (DM z -7.06) | 76.85 vs 74.54 (-2.31, -3.10%): does not beat, significantly worse (DM z -5.85) |
| rv_gauss | variance/nll | 6.0371 vs 6.0292 (-0.0079): does not beat, noise (DM z -0.33) | 6.2362 vs 6.2250 (-0.0112): does not beat, noise (DM z -0.41) | 6.3749 vs 6.3620 (-0.0129): does not beat, noise (DM z -0.42) |
| rv_gauss | variance/pit_ks | 0.1061 vs 0.0283 (-0.0778): does not beat, significantly worse (boot z -8.99) | 0.1085 vs 0.0281 (-0.0804): does not beat, significantly worse (boot z -8.68) | 0.1057 vs 0.0272 (-0.0785): does not beat, significantly worse (boot z -7.39) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2801 vs 0.2814 (-0.0014): does not beat, noise (boot z -0.15) | 0.2802 vs 0.2695 (+0.0107): beats, noise (boot z +0.99) | 0.2597 vs 0.2566 (+0.0031): beats, noise (boot z +0.28) |
| har | variance/crps | 55.22 vs 53.30 (-1.92, -3.60%): does not beat, significantly worse (DM z -10.70) | 67.10 vs 64.58 (-2.52, -3.90%): does not beat, significantly worse (DM z -9.58) | 76.85 vs 73.98 (-2.87, -3.87%): does not beat, significantly worse (DM z -8.45) |
| har | variance/nll | 6.0371 vs 5.9896 (-0.0475): does not beat, significantly worse (DM z -2.59) | 6.2362 vs 6.1769 (-0.0592): does not beat, significantly worse (DM z -2.98) | 6.3749 vs 6.3060 (-0.0689): does not beat, significantly worse (DM z -3.28) |
| har | variance/pit_ks | 0.1061 vs 0.0229 (-0.0832): does not beat, significantly worse (boot z -10.57) | 0.1085 vs 0.0220 (-0.0865): does not beat, significantly worse (boot z -12.64) | 0.1057 vs 0.0213 (-0.0844): does not beat, significantly worse (boot z -10.71) |
| har | variance/corr_var_err2_spearman | 0.2801 vs 0.3020 (-0.0219): does not beat, significantly worse (boot z -2.57) | 0.2802 vs 0.2984 (-0.0182): does not beat, noise (boot z -1.79) | 0.2597 vs 0.2894 (-0.0298): does not beat, significantly worse (boot z -2.58) |

## Backtest (costs included)

- n_trades: 283
- total_return: 0.0230
- sharpe_net: 3.8681
- sharpe_gross: 3.8681
- sortino: 5.4710
- max_drawdown: 0.0327
- hit_rate: 0.5371
- hit_rate_gross: 0.5371
- profit_factor: 1.1128
- avg_hold_bars: 13.9117
- exposure: 0.2652
- turnover: 574.2293
- fees_paid: 0.0000
- traded_notional: 5742390.9772
- breakeven_cost_bps: 0.8007
- gross_edge_per_trade_bps: 0.8254
- costs_paid: 0.0000
- gross_pnl: 229.8980
- net_pnl: 229.8980

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 39.0691, indicator 245.3233 (clip 20).
Clipped steps over the run: main 6.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6709 / 2.7233 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9332 / 2.3838 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5653 / 13.1094 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.8284 / 11.9404 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.7490 / 19.9078 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 36.2441 / 245.3233 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 39.0691 / 202.7994 | 1.0000 / 7.0000 | 2.3% / 16.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.1092 / 38.7761 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.941 (corr skip/tower=0.581), h1=0.928 (corr skip/tower=0.532), h2=0.900 (corr skip/tower=0.542).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5453, long_above 0.5064, short_below 0.4802, median 0.4900. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.30% | +3.87 | +3.27% | 283 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.78% .. +4.25%) | -0.28% | -0.60 | | |

The random null enters at the strategy's rate (0.0259 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 79% on net Sharpe and 87% on gross return.
