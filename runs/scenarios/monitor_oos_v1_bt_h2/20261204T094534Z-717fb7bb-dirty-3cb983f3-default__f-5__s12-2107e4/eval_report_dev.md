# Evaluation report - dev split - run `20261204T094534Z-717fb7bb-dirty-3cb983f3-default__f-5__s12-2107e4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10435 | 11204 | 11674 |
| n_eff of the scored moves (n scored // bars ahead) | 1043 | 746 | 583 |
| true up-rate | 0.4787 | 0.4775 | 0.4802 |
| calls up (predicted up-rate) | 0.7555 | 0.8044 | 0.7443 |
| accuracy | 0.4857 | 0.4834 | 0.4870 |
| balanced accuracy | 0.4966 | 0.4971 | 0.4966 |
| precision (up) | 0.4764 | 0.4757 | 0.4780 |
| recall / sensitivity (up) | 0.7520 | 0.8013 | 0.7408 |
| specificity (down) | 0.2412 | 0.1929 | 0.2525 |
| F1 (up) | 0.5833 | 0.5970 | 0.5810 |
| MCC | -0.0080 | -0.0073 | -0.0077 |
| AUC | 0.5038 | 0.5079 | 0.5062 |
| AUC unmasked (every bar that moved, no deadband) | 0.5065 | 0.5077 | 0.5068 |
| Brier | 0.2501 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0240 | 0.0247 | 0.0215 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0213 | 0.0225 | 0.0198 |
| TP / FP / TN / FN | 3756 / 4128 / 1312 / 1239 | 4287 / 4725 / 1129 / 1063 | 4153 / 4536 / 1532 / 1453 |
| Gaussian readout: calls up | 0.5339 | 0.5732 | 0.5731 |
| Gaussian readout: MCC | -0.0076 | -0.0186 | -0.0207 |
| Gaussian readout: AUC | 0.4944 | 0.4911 | 0.4932 |
| Gaussian readout: Brier | 0.2501 | 0.2500 | 0.2501 |
| Gaussian readout: ECE | 0.0224 | 0.0227 | 0.0202 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.27 | 158.59 | 184.43 |
| RMSE ($), raw heads | 130.28 | 161.12 | 187.08 |
| RMSE ($), zero prediction | 128.21 | 158.57 | 184.39 |
| MAE ($), served | 83.98 | 103.39 | 119.79 |
| MAE ($), raw heads | 85.31 | 105.23 | 122.03 |
| MAE ($), zero prediction | 83.96 | 103.38 | 119.78 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0009 | -0.0002 | -0.0005 |
| skill vs zero, raw heads | -0.0326 | -0.0325 | -0.0293 |
| EV, served | -0.0007 | -0.0002 | -0.0003 |
| EV, raw heads | -0.0290 | -0.0293 | -0.0268 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0245 | -0.0392 | -0.0098 |
| corr, Spearman, raw heads | -0.0179 | -0.0297 | -0.0219 |
| mean predicted ($), served | 0.35 | 0.07 | 0.28 |
| mean predicted ($), raw heads | 4.43 | 4.56 | 3.99 |
| mean realised ($) | -4.42 | -6.64 | -8.85 |
| share predicted up, raw heads | 0.5075 | 0.5592 | 0.5653 |
| share realised up | 0.4805 | 0.4803 | 0.4829 |
| shrink beta (served = beta x raw, fit on cal) | 0.0793 | 0.0154 | 0.0690 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.43 | 76.56 | 89.28 |
| CRPSS vs constant variance | 0.0306 | 0.0343 | 0.0299 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0448 | 0.0427 | 0.0422 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0388 | 0.0359 | 0.0347 |
| NLL | 6.1285 | 6.3387 | 6.4996 |
| PIT KS | 0.0689 | 0.0598 | 0.0641 |
| var / err^2 Spearman | 0.3068 | 0.2978 | 0.2656 |
| coverage of the 90% interval | 0.9026 | 0.9038 | 0.8974 |
| width of the 90% interval ($) | 378.95 | 472.55 | 542.27 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0016 | [-0.0363, 0.0401] | NOISE |
| h1 | 0.0114 | [-0.0316, 0.0533] | NOISE |
| h2 | -0.0023 | [-0.0461, 0.0444] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.079 / h1 0.015 / h2 0.069) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6710 | 0.0905 | 0.6018 |
| abs(d h1) <= abs(d h2) | 0.6573 | 0.9597 | 0.5719 |
| full chain h0 <= h1 <= h2 | 0.4274 | 0.0844 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6130 | 0.6546 | 0.7173 | 0.4965 |
| expected if the two signs were independent | 0.5038 | 0.5361 | 0.5312 | 0.3634 |

- P(up) unanimity (all three horizons call the same side): 0.8722

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0080 vs -0.0054 (-0.0026): does not beat, noise (boot z -0.35) | -0.0073 vs -0.0097 (+0.0024): beats, noise (boot z +0.19) | -0.0077 vs -0.0042 (-0.0035): does not beat, noise (boot z -0.24) |
| logreg_lags | direction/auc | 0.5038 vs 0.5043 (-0.0005): does not beat, noise (boot z -0.19) | 0.5079 vs 0.5059 (+0.0020): beats, noise (boot z +0.45) | 0.5062 vs 0.5081 (-0.0019): does not beat, noise (boot z -0.38) |
| logreg_lags | direction/brier | 0.2501 vs 0.2524 (+0.0023): beats (DM z +2.47) | 0.2500 vs 0.2525 (+0.0025): beats (DM z +2.15) | 0.2500 vs 0.2526 (+0.0025): beats, noise (DM z +1.74) |
| logreg_lags | direction/ece_pos | 0.0240 vs 0.0436 (+0.0196): beats (boot z +4.24) | 0.0247 vs 0.0488 (+0.0242): beats (boot z +3.62) | 0.0215 vs 0.0488 (+0.0273): beats (boot z +3.39) |
| logreg_lags | direction/acc | 0.4857 vs 0.4862 (-0.0006): does not beat, noise (DM z -0.18) | 0.4834 vs 0.4831 (+0.0003): beats, noise (DM z +0.05) | 0.4870 vs 0.4865 (+0.0005): beats, noise (DM z +0.08) |
| logreg_lags | direction/bal_acc | 0.4966 vs 0.4977 (-0.0012): does not beat, noise (boot z -0.37) | 0.4971 vs 0.4960 (+0.0011): beats, noise (boot z +0.21) | 0.4966 vs 0.4983 (-0.0017): does not beat, noise (boot z -0.27) |
| contrarian | direction/mcc | -0.0080 vs 0.0163 (-0.0243): does not beat, noise (boot z -1.07) | -0.0073 vs -0.0100 (+0.0026): beats, noise (boot z +0.13) | -0.0077 vs -0.0323 (+0.0246): beats, noise (boot z +1.28) |
| contrarian | direction/auc | 0.5038 vs 0.5105 (-0.0067): does not beat, noise (boot z -0.54) | 0.5079 vs 0.5065 (+0.0014): beats, noise (boot z +0.12) | 0.5062 vs 0.4955 (+0.0107): beats, noise (boot z +1.12) |
| contrarian | direction/brier | 0.2501 vs 0.2507 (+0.0007): beats, noise (DM z +1.34) | 0.2500 vs 0.2516 (+0.0015): beats (DM z +1.98) | 0.2500 vs 0.2528 (+0.0028): beats (DM z +2.45) |
| contrarian | direction/ece_pos | 0.0240 vs 0.0361 (+0.0122): beats (boot z +2.26) | 0.0247 vs 0.0435 (+0.0188): beats (boot z +2.72) | 0.0215 vs 0.0560 (+0.0345): beats (boot z +3.49) |
| contrarian | direction/acc | 0.4857 vs 0.4909 (-0.0053): does not beat, noise (DM z -0.57) | 0.4834 vs 0.4816 (+0.0018): beats, noise (DM z +0.24) | 0.4870 vs 0.4752 (+0.0117): beats, noise (DM z +1.45) |
| contrarian | direction/bal_acc | 0.4966 vs 0.5058 (-0.0093): does not beat, noise (boot z -1.00) | 0.4971 vs 0.4962 (+0.0009): beats, noise (boot z +0.11) | 0.4966 vs 0.4871 (+0.0096): beats, noise (boot z +1.18) |
| class_prior | direction/mcc | -0.0080 vs 0.0000 (-0.0080): does not beat, noise (boot z -0.33) | -0.0073 vs 0.0000 (-0.0073): does not beat, noise (boot z -0.27) | -0.0077 vs 0.0000 (-0.0077): does not beat, noise (boot z -0.29) |
| class_prior | direction/auc | 0.5038 vs 0.5000 (+0.0038): beats, noise (boot z +0.27) | 0.5079 vs 0.5000 (+0.0079): beats, noise (boot z +0.47) | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +0.35) |
| class_prior | direction/brier | 0.2501 vs 0.2508 (+0.0007): beats (DM z +2.27) | 0.2500 vs 0.2510 (+0.0009): beats (DM z +2.18) | 0.2500 vs 0.2510 (+0.0010): beats, noise (DM z +1.82) |
| class_prior | direction/ece_pos | 0.0240 vs 0.0351 (+0.0111): beats, noise (boot z +1.80) | 0.0247 vs 0.0386 (+0.0139): beats, noise (boot z +1.90) | 0.0215 vs 0.0379 (+0.0164): beats, noise (boot z +1.82) |
| class_prior | direction/acc | 0.4857 vs 0.4787 (+0.0070): beats, noise (DM z +0.63) | 0.4834 vs 0.4775 (+0.0059): beats, noise (DM z +0.52) | 0.4870 vs 0.4802 (+0.0068): beats, noise (DM z +0.48) |
| class_prior | direction/bal_acc | 0.4966 vs 0.5000 (-0.0034): does not beat, noise (boot z -0.33) | 0.4971 vs 0.5000 (-0.0029): does not beat, noise (boot z -0.27) | 0.4966 vs 0.5000 (-0.0034): does not beat, noise (boot z -0.29) |
| zero_delta | delta/rmse | 128.27 vs 128.21 (-0.06, -0.05%): does not beat, noise (DM z -1.16) | 158.59 vs 158.57 (-0.02, -0.01%): does not beat, noise (DM z -1.35) | 184.43 vs 184.39 (-0.04, -0.02%): does not beat, noise (DM z -0.55) |
| zero_delta | delta/mae | 83.98 vs 83.96 (-0.02, -0.02%): does not beat, noise (DM z -0.61) | 103.39 vs 103.38 (-0.01, -0.01%): does not beat, noise (DM z -0.82) | 119.79 vs 119.78 (-0.01, -0.01%): does not beat, noise (DM z -0.29) |
| mean_delta | delta/rmse | 128.27 vs 128.37 (+0.10, +0.08%): beats, noise (DM z +1.55) | 158.59 vs 158.87 (+0.28, +0.18%): beats, noise (DM z +1.90) | 184.43 vs 184.84 (+0.41, +0.22%): beats, noise (DM z +1.85) |
| mean_delta | delta/mae | 83.98 vs 84.16 (+0.18, +0.21%): beats (DM z +2.60) | 103.39 vs 103.68 (+0.29, +0.28%): beats (DM z +2.37) | 119.79 vs 120.16 (+0.37, +0.31%): beats, noise (DM z +1.94) |
| const_var | variance/crps | 62.43 vs 64.40 (+1.97, +3.06%): beats (DM z +10.24) | 76.56 vs 79.28 (+2.72, +3.43%): beats (DM z +10.40) | 89.28 vs 92.03 (+2.75, +2.99%): beats (DM z +7.96) |
| const_var | variance/nll | 6.1285 vs 6.2758 (+0.1473): beats (DM z +4.74) | 6.3387 vs 6.4896 (+0.1510): beats (DM z +3.78) | 6.4996 vs 6.6421 (+0.1425): beats (DM z +3.65) |
| const_var | variance/pit_ks | 0.0689 vs 0.0954 (+0.0265): beats (boot z +4.54) | 0.0598 vs 0.0984 (+0.0385): beats (boot z +5.88) | 0.0641 vs 0.1008 (+0.0367): beats (boot z +5.62) |
| const_var | variance/corr_var_err2_spearman | 0.3068 vs 0.0000 (+0.3068): beats (boot z +11.36) | 0.2978 vs 0.0000 (+0.2978): beats (boot z +10.53) | 0.2656 vs 0.0000 (+0.2656): beats (boot z +8.42) |
| rv_gauss | variance/crps | 62.43 vs 61.91 (-0.53, -0.85%): does not beat, significantly worse (DM z -3.12) | 76.56 vs 76.43 (-0.13, -0.17%): does not beat, noise (DM z -0.53) | 89.28 vs 88.84 (-0.44, -0.50%): does not beat, noise (DM z -1.25) |
| rv_gauss | variance/nll | 6.1285 vs 6.1786 (+0.0501): beats (DM z +2.38) | 6.3387 vs 6.3990 (+0.0603): beats (DM z +2.64) | 6.4996 vs 6.5516 (+0.0520): beats (DM z +1.99) |
| rv_gauss | variance/pit_ks | 0.0689 vs 0.0239 (-0.0450): does not beat, significantly worse (boot z -8.64) | 0.0598 vs 0.0253 (-0.0345): does not beat, significantly worse (boot z -5.57) | 0.0641 vs 0.0268 (-0.0373): does not beat, significantly worse (boot z -5.55) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3068 vs 0.2990 (+0.0078): beats, noise (boot z +0.95) | 0.2978 vs 0.2784 (+0.0194): beats (boot z +2.15) | 0.2656 vs 0.2610 (+0.0047): beats, noise (boot z +0.46) |
| har | variance/crps | 62.43 vs 61.52 (-0.92, -1.49%): does not beat, significantly worse (DM z -6.23) | 76.56 vs 75.89 (-0.66, -0.87%): does not beat, significantly worse (DM z -3.67) | 89.28 vs 88.14 (-1.14, -1.29%): does not beat, significantly worse (DM z -4.38) |
| har | variance/nll | 6.1285 vs 6.1201 (-0.0084): does not beat, noise (DM z -0.47) | 6.3387 vs 6.3301 (-0.0086): does not beat, noise (DM z -0.50) | 6.4996 vs 6.4767 (-0.0229): does not beat, noise (DM z -1.08) |
| har | variance/pit_ks | 0.0689 vs 0.0277 (-0.0412): does not beat, significantly worse (boot z -10.94) | 0.0598 vs 0.0293 (-0.0305): does not beat, significantly worse (boot z -6.44) | 0.0641 vs 0.0321 (-0.0320): does not beat, significantly worse (boot z -7.30) |
| har | variance/corr_var_err2_spearman | 0.3068 vs 0.3244 (-0.0176): does not beat, significantly worse (boot z -2.57) | 0.2978 vs 0.3113 (-0.0135): does not beat, noise (boot z -1.67) | 0.2656 vs 0.2986 (-0.0330): does not beat, significantly worse (boot z -2.90) |

## Backtest (costs included)

- n_trades: 320
- total_return: -0.0338
- sharpe_net: -3.2842
- sharpe_gross: -3.2842
- sortino: -4.5349
- max_drawdown: 0.0817
- hit_rate: 0.5500
- hit_rate_gross: 0.5500
- profit_factor: 0.9164
- avg_hold_bars: 12.6250
- exposure: 0.2720
- turnover: 643.2126
- fees_paid: 0.0000
- traded_notional: 6431995.6719
- breakeven_cost_bps: -1.0524
- gross_edge_per_trade_bps: -1.0188
- costs_paid: 0.0000
- gross_pnl: -338.4669
- net_pnl: -338.4669

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 120.2572, indicator 270.9306 (clip 20).
Clipped steps over the run: main 6.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 74.9725 / 23.6293 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3322.0000 / 3609.0000 / 3807.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0774 / 4.9849 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3283.0000 / 3620.0000 / 3763.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0434 / 3.7899 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3347.0000 / 3636.0000 / 3875.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.7608 / 25.7256 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3891.0000 / 4325.0000 / 4614.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.7214 / 22.8113 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3273.0000 / 3601.0000 / 3805.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.5949 / 86.1657 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3275.0000 / 3568.0000 / 3849.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 120.2572 / 270.9306 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3391.0000 / 3765.0000 / 3958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.1558 / 22.6812 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3312.0000 / 3657.0000 / 3843.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.881 (corr skip/tower=0.420), h1=0.721 (corr skip/tower=0.431), h2=0.688 (corr skip/tower=0.503).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-16T09:14:00 .. 2026-06-26T16:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.895, long_above 0.5073, short_below 0.4984, median 0.5018. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.38% | -3.28 | +8.17% | 320 |
| buy and hold | -10.03% | -7.43 | +12.75% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.23% .. +5.61%) | -0.04% | -0.06 | | |

The random null enters at the strategy's rate (0.0296 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 20% of its seeds on net return, 25% on net Sharpe and 20% on gross return.
